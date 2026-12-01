from __future__ import annotations

import html
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict
from urllib.parse import unquote

import httpx

from app.config import JOB_CACHE_TTL_SECONDS, JSEARCH_RAPIDAPI_KEY, SERPAPI_API_KEY, TAVILY_API_KEY

logger = logging.getLogger(__name__)

PROVIDER_TIMEOUT_SECONDS = 12.0
VALID_PROVIDERS = ("jsearch", "serpapi", "public_linkedin")


class JobListing(TypedDict):
    """Normalized job listing returned by every provider tier."""

    title: str
    company: str
    location: str
    posted_at: str
    employment_type: str
    is_remote: Optional[bool]
    salary: str
    apply_url: str
    description_snippet: str
    provider: str


_cache_lock = threading.Lock()
_job_cache: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]] = {}


def clear_job_cache() -> None:
    """Clear the in-memory job search cache (primarily for tests)."""
    with _cache_lock:
        _job_cache.clear()


def _get_setting(env_name: str, fallback: Optional[str]) -> str:
    """Prefer live env var for testability while falling back to config defaults."""
    return (os.getenv(env_name) or fallback or "").strip()


def _clean_snippet(text: Optional[str], max_chars: int = 360) -> str:
    """Collapse whitespace and bound job description previews."""
    if not text:
        return "No description provided."
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def _build_query_text(
    query: str,
    location: str = "",
    remote_only: bool = False,
    experience_level: str = "",
) -> str:
    """Assemble a clean search phrase from structured filters."""
    parts = [query.strip()]
    if experience_level.strip():
        parts.insert(0, experience_level.strip())
    if remote_only and "remote" not in query.lower():
        parts.append("remote")
    if location.strip():
        parts.append(f"in {location.strip()}")
    return " ".join(parts)


def _format_jsearch_salary(item: Dict[str, Any]) -> str:
    min_sal = item.get("job_min_salary")
    max_sal = item.get("job_max_salary")
    currency = item.get("job_salary_currency") or ""
    period = item.get("job_salary_period") or ""
    if min_sal is None and max_sal is None:
        return ""
    if min_sal is not None and max_sal is not None and min_sal != max_sal:
        amount = f"{min_sal}-{max_sal}"
    else:
        amount = str(min_sal if min_sal is not None else max_sal)
    return " ".join(part for part in (currency, amount, period) if part).strip()


def _search_jsearch(
    query: str,
    location: str = "",
    remote_only: bool = False,
    experience_level: str = "",
    limit: int = 8,
) -> Tuple[List[JobListing], Optional[str]]:
    """Tier 1: Search Google for Jobs listings (including LinkedIn) via RapidAPI JSearch."""
    api_key = _get_setting("JSEARCH_RAPIDAPI_KEY", JSEARCH_RAPIDAPI_KEY)
    if not api_key:
        return [], "JSearch skipped: JSEARCH_RAPIDAPI_KEY not configured."

    params: Dict[str, str] = {
        "query": _build_query_text(query, location, remote_only, experience_level),
        "page": "1",
        "num_pages": "1",
    }
    if remote_only:
        params["remote_jobs_only"] = "true"

    headers = {
        "X-RapidAPI-Key": api_key,
        "X-RapidAPI-Host": "jsearch.p.rapidapi.com",
    }

    try:
        with httpx.Client(timeout=PROVIDER_TIMEOUT_SECONDS) as client:
            resp = client.get("https://jsearch.p.rapidapi.com/search", params=params, headers=headers)
        if resp.status_code != 200:
            return [], f"JSearch returned HTTP {resp.status_code}."
        payload = resp.json()
    except Exception as exc:
        return [], f"JSearch request failed ({type(exc).__name__})."

    items = payload.get("data") or []
    if not isinstance(items, list) or not items:
        return [], "JSearch returned no job listings."

    jobs: List[JobListing] = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        loc_parts = [item.get("job_city"), item.get("job_state"), item.get("job_country")]
        loc_text = item.get("job_location") or ", ".join(p for p in loc_parts if p) or "Not specified"
        apply_url = item.get("job_apply_link") or item.get("job_google_link") or ""
        if not apply_url:
            continue
        jobs.append({
            "title": item.get("job_title") or "Untitled Role",
            "company": item.get("employer_name") or "Unknown Company",
            "location": loc_text,
            "posted_at": item.get("job_posted_at") or item.get("job_posted_at_datetime_utc") or "Recent",
            "employment_type": item.get("job_employment_type") or "",
            "is_remote": item.get("job_is_remote"),
            "salary": _format_jsearch_salary(item),
            "apply_url": apply_url,
            "description_snippet": _clean_snippet(item.get("job_description")),
            "provider": "jsearch",
        })

    if not jobs:
        return [], "JSearch results contained no usable apply links."
    return jobs, None


def _pick_serpapi_apply_url(item: Dict[str, Any]) -> str:
    """Prefer a LinkedIn apply link when multiple apply_options exist."""
    options = item.get("apply_options") or []
    first_link = ""
    for opt in options:
        if not isinstance(opt, dict):
            continue
        link = opt.get("link") or ""
        if not link:
            continue
        if not first_link:
            first_link = link
        if "linkedin.com" in link.lower():
            return link
    return first_link or item.get("share_link") or ""


def _search_serpapi(
    query: str,
    location: str = "",
    remote_only: bool = False,
    experience_level: str = "",
    limit: int = 8,
) -> Tuple[List[JobListing], Optional[str]]:
    """Tier 2: Search structured Google Jobs listings via SerpApi."""
    api_key = _get_setting("SERPAPI_API_KEY", SERPAPI_API_KEY)
    if not api_key:
        return [], "SerpApi skipped: SERPAPI_API_KEY not configured."

    search_terms = [experience_level.strip(), query.strip()]
    if remote_only and "remote" not in query.lower():
        search_terms.append("remote")
    params: Dict[str, str] = {
        "engine": "google_jobs",
        "q": " ".join(t for t in search_terms if t),
        "api_key": api_key,
    }
    if location.strip():
        params["location"] = location.strip()

    try:
        with httpx.Client(timeout=PROVIDER_TIMEOUT_SECONDS) as client:
            resp = client.get("https://serpapi.com/search.json", params=params)
        if resp.status_code != 200:
            return [], f"SerpApi returned HTTP {resp.status_code}."
        payload = resp.json()
    except Exception as exc:
        return [], f"SerpApi request failed ({type(exc).__name__})."

    if payload.get("error"):
        return [], f"SerpApi error: {payload['error']}"

    items = payload.get("jobs_results") or []
    if not isinstance(items, list) or not items:
        return [], "SerpApi returned no job listings."

    jobs: List[JobListing] = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        apply_url = _pick_serpapi_apply_url(item)
        if not apply_url:
            continue
        ext = item.get("detected_extensions") or {}
        jobs.append({
            "title": item.get("title") or "Untitled Role",
            "company": item.get("company_name") or "Unknown Company",
            "location": item.get("location") or (location.strip() or "Not specified"),
            "posted_at": ext.get("posted_at") or "Recent",
            "employment_type": ext.get("schedule_type") or "",
            "is_remote": ext.get("work_from_home") if "work_from_home" in ext else None,
            "salary": ext.get("salary") or "",
            "apply_url": apply_url,
            "description_snippet": _clean_snippet(item.get("description")),
            "provider": "serpapi",
        })

    if not jobs:
        return [], "SerpApi results contained no usable apply links."
    return jobs, None


def _parse_linkedin_web_title(raw_title: str) -> Tuple[str, str]:
    """Best-effort split of LinkedIn web result titles into (title, company)."""
    cleaned = re.sub(r"\s*\|\s*LinkedIn\s*$", "", raw_title or "", flags=re.I).strip()
    hiring_match = re.match(r"^(?P<company>.+?)\s+hiring\s+(?P<role>.+)$", cleaned, flags=re.I)
    if hiring_match:
        return hiring_match.group("role").strip(), hiring_match.group("company").strip()
    if " - " in cleaned:
        role, rest = cleaned.split(" - ", 1)
        return role.strip(), rest.strip()
    return cleaned or "LinkedIn Job Listing", "LinkedIn"


def _strip_html(raw: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", raw or "")
    return html.unescape(" ".join(cleaned.split()))


def _public_web_search(query: str, max_results: int = 8) -> Tuple[List[Dict[str, str]], List[str]]:
    """Run public web search waterfall (Tavily -> duckduckgo_search -> DuckDuckGo HTML)."""
    notes: List[str] = []
    tavily_key = _get_setting("TAVILY_API_KEY", TAVILY_API_KEY)
    if tavily_key:
        try:
            from tavily import TavilyClient

            res = TavilyClient(api_key=tavily_key).search(query=query, max_results=max_results)
            hits = [
                {
                    "title": r.get("title", "LinkedIn Job Listing"),
                    "url": r.get("url", ""),
                    "snippet": r.get("content", ""),
                    "date": r.get("published_date", "Recent"),
                }
                for r in res.get("results", [])
                if r.get("url")
            ]
            if hits:
                return hits, notes
        except Exception as exc:
            notes.append(f"Tavily notice: {type(exc).__name__}")

    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        hits = [
            {
                "title": r.get("title", "LinkedIn Job Listing"),
                "url": r.get("href") or r.get("url", ""),
                "snippet": r.get("body") or r.get("snippet", ""),
                "date": "Recent",
            }
            for r in results
            if r.get("href") or r.get("url")
        ]
        if hits:
            return hits, notes
    except Exception as exc:
        notes.append(f"DDGS notice: {type(exc).__name__}")

    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        }
        with httpx.Client(timeout=10.0, follow_redirects=True, headers=headers) as client:
            resp = client.post("https://html.duckduckgo.com/html/", data={"q": query})
        if resp.status_code == 200:
            title_pat = re.compile(
                r'<h2\s+class="result__title"[^>]*>\s*<a[^>]*href="(?P<url>[^"]+)"[^>]*>(?P<title>.*?)</a>',
                re.DOTALL | re.I,
            )
            snip_pat = re.compile(
                r'<a\s+class="result__snippet"[^>]*>(?P<snippet>.*?)</a>',
                re.DOTALL | re.I,
            )
            titles = title_pat.findall(resp.text)
            snippets = snip_pat.findall(resp.text)
            hits = []
            for idx, (raw_url, raw_title) in enumerate(titles[:max_results]):
                actual_url = unquote(raw_url.split("uddg=")[-1].split("&")[0]) if "uddg=" in raw_url else raw_url
                hits.append({
                    "title": _strip_html(raw_title),
                    "url": actual_url,
                    "snippet": _strip_html(snippets[idx]) if idx < len(snippets) else "",
                    "date": "Recent",
                })
            if hits:
                return hits, notes
    except Exception as exc:
        notes.append(f"HTTP fallback notice: {type(exc).__name__}")

    return [], notes


def _search_public_linkedin(
    query: str,
    location: str = "",
    remote_only: bool = False,
    experience_level: str = "",
    limit: int = 8,
) -> Tuple[List[JobListing], Optional[str]]:
    """Tier 3: Search public LinkedIn job pages via Tavily / DuckDuckGo fallback."""
    phrase = _build_query_text(query, location, remote_only, experience_level)
    articles: List[Dict[str, str]] = []
    notes: List[str] = []

    for site_filter in ("site:linkedin.com/jobs/view", "site:linkedin.com/jobs"):
        found, search_notes = _public_web_search(f"{site_filter} {phrase}", max_results=limit)
        notes.extend(search_notes)
        linkedin_hits = [a for a in found if "linkedin.com/jobs" in (a.get("url") or "").lower()]
        if linkedin_hits:
            articles = linkedin_hits
            break
        if found and not articles:
            articles = found

    if not articles:
        detail = "; ".join(notes) if notes else "no public LinkedIn job results found."
        return [], f"Public LinkedIn search returned no results ({detail})."

    jobs: List[JobListing] = []
    for item in articles[:limit]:
        url = (item.get("url") or "").strip()
        if not url:
            continue
        title, company = _parse_linkedin_web_title(item.get("title", ""))
        jobs.append({
            "title": title,
            "company": company,
            "location": location.strip() or ("Remote" if remote_only else "See listing"),
            "posted_at": item.get("date") or "Recent",
            "employment_type": "",
            "is_remote": True if remote_only else None,
            "salary": "",
            "apply_url": url,
            "description_snippet": _clean_snippet(item.get("snippet")),
            "provider": "public_linkedin",
        })

    if not jobs:
        return [], "Public LinkedIn search returned no usable URLs."
    return jobs, None


_PROVIDER_RUNNERS: Dict[str, Callable[..., Tuple[List[JobListing], Optional[str]]]] = {
    "jsearch": _search_jsearch,
    "serpapi": _search_serpapi,
    "public_linkedin": _search_public_linkedin,
}


def search_jobs(
    query: str,
    location: str = "",
    remote_only: bool = False,
    experience_level: str = "",
    limit: int = 8,
    preferred_source: str = "auto",
) -> Dict[str, Any]:
    """Run the 3-tier job search waterfall with short-lived TTL caching."""
    clean_query = (query or "").strip()
    if not clean_query:
        return {"jobs": [], "provider_used": None, "cached": False, "errors": ["Search query cannot be empty."]}

    capped_limit = max(1, min(int(limit or 8), 15))
    source_key = (preferred_source or "auto").strip().lower()
    if source_key == "auto":
        order = list(VALID_PROVIDERS)
    elif source_key in _PROVIDER_RUNNERS:
        order = [source_key]
    else:
        return {
            "jobs": [],
            "provider_used": None,
            "cached": False,
            "errors": [f"Unknown preferred_source '{preferred_source}'. Use 'auto', 'jsearch', 'serpapi', or 'public_linkedin'."],
        }

    cache_key = (
        clean_query.casefold(),
        location.strip().casefold(),
        bool(remote_only),
        experience_level.strip().casefold(),
        capped_limit,
        source_key,
    )

    ttl = max(0, int(os.getenv("JOB_CACHE_TTL_SECONDS") or JOB_CACHE_TTL_SECONDS))
    now = time.monotonic()
    if ttl > 0:
        with _cache_lock:
            entry = _job_cache.get(cache_key)
            if entry and (now - entry[0]) < ttl:
                cached_result = dict(entry[1])
                cached_result["cached"] = True
                return cached_result

    errors: List[str] = []
    for provider_name in order:
        runner = _PROVIDER_RUNNERS[provider_name]
        jobs, err = runner(
            query=clean_query,
            location=location.strip(),
            remote_only=bool(remote_only),
            experience_level=experience_level.strip(),
            limit=capped_limit,
        )
        if jobs:
            result = {
                "jobs": jobs[:capped_limit],
                "provider_used": provider_name,
                "cached": False,
                "errors": errors,
            }
            if ttl > 0:
                with _cache_lock:
                    _job_cache[cache_key] = (time.monotonic(), dict(result))
            return result
        if err:
            errors.append(err)

    return {"jobs": [], "provider_used": None, "cached": False, "errors": errors}


def format_jobs_markdown(query: str, result: Dict[str, Any]) -> str:
    """Format normalized job search results as Markdown with verified apply links."""
    jobs: List[JobListing] = result.get("jobs") or []
    errors: List[str] = result.get("errors") or []
    if not jobs:
        details = f" (Notes: {'; '.join(errors)})" if errors else ""
        return f"No job listings found for '{query}'{details}."

    provider = result.get("provider_used") or "unknown"
    cache_note = " (cached)" if result.get("cached") else ""
    cards: List[str] = []
    links: List[str] = []

    for idx, job in enumerate(jobs, start=1):
        meta_bits = [f"**Company**: {job['company']}", f"**Location**: {job['location']}"]
        if job.get("is_remote") is True:
            meta_bits.append("**Remote**: Yes")
        if job.get("employment_type"):
            meta_bits.append(f"**Type**: {job['employment_type']}")
        if job.get("salary"):
            meta_bits.append(f"**Salary**: {job['salary']}")
        if job.get("posted_at"):
            meta_bits.append(f"**Posted**: {job['posted_at']}")

        cards.append(
            f"{idx}. **{job['title']}** — {job['company']}\n"
            f"   - {' | '.join(meta_bits)}\n"
            f"   - **Summary**: {job['description_snippet']}\n"
            f"   - **Apply Link**: [{job['title']} at {job['company']}]({job['apply_url']})"
        )
        links.append(f"- [{job['title']} — {job['company']}]({job['apply_url']}) ({job['location']})")

    return (
        f"### Untrusted job search results for '{query}' via `{provider}`{cache_note}:\n\n"
        + "\n\n".join(cards)
        + "\n\n### Verified Resource Links:\n"
        + "\n".join(links)
    )
