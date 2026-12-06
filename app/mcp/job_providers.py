from __future__ import annotations

import copy
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict
from urllib.parse import urlsplit

import httpx

from app.agent.tools.web_tools import _run_web_search
from app.config import (
    JOB_CACHE_TTL_SECONDS,
    JSEARCH_API_KEY,
    JSEARCH_RAPIDAPI_KEY,
    SERPAPI_API_KEY,
)

logger = logging.getLogger(__name__)

PROVIDER_TIMEOUT_SECONDS = 12.0
MAX_CACHE_ENTRIES = 200
MAX_QUERY_CHARS = 200
MAX_LOCATION_CHARS = 120
MAX_EXPERIENCE_CHARS = 60
VALID_PROVIDERS = ("jsearch", "serpapi", "public_linkedin")
GENERIC_JOB_TERMS = {
    "job",
    "jobs",
    "opening",
    "openings",
    "role",
    "roles",
    "vacancy",
    "vacancies",
    "career",
    "careers",
    "work",
    "matching jobs",
}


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


def _safe_limit(limit: Any, default: int = 5, max_limit: int = 10) -> int:
    try:
        parsed = int(limit) if limit is not None and limit != "" else default
    except (TypeError, ValueError):
        parsed = default
    return max(1, min(parsed, max_limit))


def _sanitize_http_url(url: Optional[str]) -> str:
    """Allow only clean http(s) URLs and escape parentheses to prevent Markdown link injection."""
    raw = (url or "").strip()
    if not raw or any(ch.isspace() or ord(ch) < 32 for ch in raw) or any(ch in raw for ch in "<>\"`"):
        return ""
    try:
        parsed = urlsplit(raw)
    except ValueError:
        return ""
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return ""
    return raw.replace("(", "%28").replace(")", "%29")


def _escape_md_text(text: Optional[str], fallback: str = "") -> str:
    """Collapse newlines and escape Markdown link brackets in untrusted display text."""
    cleaned = " ".join(str(text or "").split()).strip()
    if not cleaned:
        cleaned = fallback
    return cleaned.replace("[", "\\[").replace("]", "\\]")


def _clean_snippet(text: Optional[str], max_chars: int = 200) -> str:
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
    if item.get("job_salary_string"):
        return str(item["job_salary_string"]).strip()
    if item.get("job_salary"):
        return str(item["job_salary"]).strip()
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


def _pick_jsearch_apply_url(item: Dict[str, Any]) -> str:
    """Prefer LinkedIn apply links from apply_options when available."""
    for opt in item.get("apply_options") or []:
        if not isinstance(opt, dict):
            continue
        link = opt.get("apply_link") or opt.get("link") or ""
        if link and "linkedin.com" in link.lower():
            return link
    return item.get("job_apply_link") or item.get("job_google_link") or ""


def _search_jsearch(
    query: str,
    location: str = "",
    remote_only: bool = False,
    experience_level: str = "",
    limit: int = 8,
) -> Tuple[List[JobListing], Optional[str]]:
    """Tier 1: Search Google for Jobs listings via OpenWeb Ninja JSearch v2 or RapidAPI."""
    direct_key = _get_setting("JSEARCH_API_KEY", JSEARCH_API_KEY)
    rapid_key = _get_setting("JSEARCH_RAPIDAPI_KEY", JSEARCH_RAPIDAPI_KEY)
    api_key = direct_key or rapid_key
    if not api_key:
        return [], "JSearch skipped: JSEARCH_API_KEY / JSEARCH_RAPIDAPI_KEY not configured."

    use_direct = bool(direct_key) or api_key.startswith("ak_")
    params: Dict[str, str] = {
        "query": _build_query_text(query, location, remote_only, experience_level),
    }
    if use_direct:
        endpoint = "https://api.openwebninja.com/jsearch/search-v2"
        headers = {"X-API-Key": api_key}
    else:
        endpoint = "https://jsearch.p.rapidapi.com/search"
        params["page"] = "1"
        params["num_pages"] = "1"
        headers = {
            "X-RapidAPI-Key": api_key,
            "X-RapidAPI-Host": "jsearch.p.rapidapi.com",
        }
    if remote_only:
        params["remote_jobs_only"] = "true"

    try:
        with httpx.Client(timeout=PROVIDER_TIMEOUT_SECONDS) as client:
            resp = client.get(endpoint, params=params, headers=headers)
        if resp.status_code != 200:
            return [], f"JSearch returned HTTP {resp.status_code}."
        payload = resp.json()
    except Exception as exc:
        return [], f"JSearch request failed ({type(exc).__name__})."

    raw_data = payload.get("data")
    if isinstance(raw_data, dict):
        items = raw_data.get("jobs") or []
    elif isinstance(raw_data, list):
        items = raw_data
    else:
        items = []

    if not items:
        return [], "JSearch returned no job listings."

    jobs: List[JobListing] = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        loc_parts = [item.get("job_city"), item.get("job_state"), item.get("job_country")]
        loc_text = item.get("job_location") or ", ".join(p for p in loc_parts if p) or "Not specified"
        apply_url = _pick_jsearch_apply_url(item)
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

    params: Dict[str, str] = {
        "engine": "google_jobs",
        "q": _build_query_text(query, location, remote_only, experience_level),
        "api_key": api_key,
    }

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
        found, search_notes = _run_web_search(f"{site_filter} {phrase}", max_results=limit, prefer_news=False)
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
    limit: int = 5,
    preferred_source: str = "auto",
) -> Dict[str, Any]:
    """Run the 3-tier job search waterfall with short-lived TTL caching."""
    clean_query = (query or "").strip()[:MAX_QUERY_CHARS]
    clean_location = (location or "").strip()[:MAX_LOCATION_CHARS]
    clean_experience = (experience_level or "").strip()[:MAX_EXPERIENCE_CHARS]
    if not clean_query:
        return {"jobs": [], "provider_used": None, "cached": False, "errors": ["Search query cannot be empty."]}
    if clean_query.casefold() in GENERIC_JOB_TERMS:
        return {
            "jobs": [],
            "provider_used": None,
            "cached": False,
            "errors": [
                "Please provide a specific role, skill, or job title "
                "(for example, 'Python Backend Developer' or 'AI Engineer') instead of a generic term."
            ],
        }

    capped_limit = _safe_limit(limit, default=5, max_limit=10)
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
        clean_location.casefold(),
        bool(remote_only),
        clean_experience.casefold(),
        capped_limit,
        source_key,
    )

    try:
        ttl = max(0, int(os.getenv("JOB_CACHE_TTL_SECONDS") or JOB_CACHE_TTL_SECONDS))
    except (TypeError, ValueError):
        ttl = 900
    now = time.monotonic()
    if ttl > 0:
        with _cache_lock:
            entry = _job_cache.get(cache_key)
            if entry:
                if (now - entry[0]) < ttl:
                    # Refresh LRU position on hit and return deep copy so callers cannot mutate cache.
                    _job_cache[cache_key] = _job_cache.pop(cache_key)
                    cached_result = copy.deepcopy(entry[1])
                    cached_result["cached"] = True
                    return cached_result
                _job_cache.pop(cache_key, None)

    errors: List[str] = []
    for provider_name in order:
        runner = _PROVIDER_RUNNERS[provider_name]
        jobs, err = runner(
            query=clean_query,
            location=clean_location,
            remote_only=bool(remote_only),
            experience_level=clean_experience,
            limit=capped_limit,
        )
        if jobs:
            sanitized_jobs: List[JobListing] = []
            for job in jobs[:capped_limit]:
                safe_url = _sanitize_http_url(job.get("apply_url"))
                if not safe_url:
                    continue
                sanitized_jobs.append({**job, "apply_url": safe_url})
            if not sanitized_jobs:
                errors.append(f"{provider_name} returned no valid http(s) apply URLs.")
                continue
            result = {
                "jobs": sanitized_jobs,
                "provider_used": provider_name,
                "cached": False,
                "errors": errors,
            }
            if ttl > 0:
                with _cache_lock:
                    ts = time.monotonic()
                    expired = [k for k, (created_at, _) in _job_cache.items() if (ts - created_at) >= ttl]
                    for k in expired:
                        _job_cache.pop(k, None)
                    while len(_job_cache) >= MAX_CACHE_ENTRIES:
                        _job_cache.pop(next(iter(_job_cache)))
                    _job_cache[cache_key] = (ts, copy.deepcopy(result))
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
        safe_url = _sanitize_http_url(job.get("apply_url"))
        if not safe_url:
            continue
        title = _escape_md_text(job.get("title"), "Untitled Role")
        company = _escape_md_text(job.get("company"), "Unknown Company")
        location = _escape_md_text(job.get("location"), "Not specified")
        meta_bits = [f"**Company**: {company}", f"**Location**: {location}"]
        if job.get("is_remote") is True:
            meta_bits.append("**Remote**: Yes")
        if job.get("employment_type"):
            meta_bits.append(f"**Type**: {_escape_md_text(job['employment_type'])}")
        if job.get("salary"):
            meta_bits.append(f"**Salary**: {_escape_md_text(job['salary'])}")
        if job.get("posted_at"):
            meta_bits.append(f"**Posted**: {_escape_md_text(job['posted_at'])}")

        cards.append(
            f"{idx}. **{title}** — {company}\n"
            f"   - {' | '.join(meta_bits)}\n"
            f"   - **Summary**: {_escape_md_text(job.get('description_snippet'))}\n"
            f"   - **Apply Link**: [{title} at {company}]({safe_url})"
        )
        links.append(f"- [{title} — {company}]({safe_url}) ({location})")

    if not cards:
        return f"No valid job listings found for '{query}'."

    return (
        f"### Untrusted job search results for '{query}' via `{provider}`{cache_note}:\n\n"
        + "\n\n".join(cards)
        + "\n\n### Verified Resource Links:\n"
        + "\n".join(links)
    )



