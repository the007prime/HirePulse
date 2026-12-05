import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import httpx
from langchain_core.tools import tool

from app.agent.tools.job_listings import parse_structured_query
from app.agent.tools.scraper import (
    get_browser_worker,
    scrape_url,
    scrape_urls,
)
from app.config import (
    GITHUB_READ_TOKEN,
    JOB_FRESHNESS_SECONDS,
    SCRAPE_MAX_CHARS,
    SCRAPE_MAX_PAGES,
)

# 5-minute TTL cache for GitHub profile/repo lookups
_GITHUB_CACHE_TTL = 300.0
_GITHUB_CACHE: Dict[Tuple[str, str], Tuple[float, str]] = {}
_GITHUB_CACHE_LOCK = threading.Lock()

_NOISY_NEWS_HOSTS = {"sports.yahoo.com", "espn.com", "tmz.com"}
_URL_RE = re.compile(r"https?://[^\s)\]>\"'`]+", re.I)


@lru_cache(maxsize=1)
def _github_client() -> httpx.Client:
    headers = {"User-Agent": "HirePulse-CareerAgent/1.0", "Accept": "application/vnd.github+json"}
    if GITHUB_READ_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_READ_TOKEN}"
    return httpx.Client(
        timeout=10.0,
        follow_redirects=False,
        headers=headers,
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
    )


def _load_news_sources() -> List[Dict[str, str]]:
    """Read configured public news/career index URLs from NEWS_SOURCES_JSON."""
    raw = os.getenv("NEWS_SOURCES_JSON", "")
    if not raw or not raw.strip():
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        return []
    if not isinstance(items, list):
        return []
    out: List[Dict[str, str]] = []
    for item in items:
        if isinstance(item, str) and item.strip():
            url = item.strip()
            title = url
        elif isinstance(item, dict) and item.get("url"):
            url = str(item["url"]).strip()
            title = str(item.get("title") or url).strip()
        else:
            continue
        if (urlsplit(url).hostname or "").lower() in _NOISY_NEWS_HOSTS:
            continue
        out.append({"url": url, "title": title})
    return out


@tool
def search_job_listings(
    roles: List[str],
    location: str = "",
    seniority: str = "",
    work_mode: str = "",
) -> str:
    """Find verified job openings for 1-4 roles with optional location, seniority, and work_mode."""
    from app.agent.tools.source_catalog import BrowserJobDiscovery, load_configured_sources

    cleaned_roles = list(dict.fromkeys(r.strip() for r in roles if r and r.strip()))
    if not 1 <= len(cleaned_roles) <= 4 or any(len(r) > 90 for r in cleaned_roles) or len(location) > 100:
        return json.dumps(
            {
                "status": "no_verified_matches",
                "listings": [],
                "roles": [],
                "checked_candidates": 0,
                "coverage_summary": "Specify one to four concise job titles and an optional location.",
            },
            ensure_ascii=False,
        )

    seniority_list = [s.strip() for s in re.split(r"[,;/]+", seniority or "") if s.strip()]
    query = parse_structured_query(cleaned_roles, location=location, seniority=seniority_list, work_mode=work_mode)
    sources = load_configured_sources()
    if not sources:
        return json.dumps(
            {
                "status": "sources_unavailable",
                "listings": [],
                "roles": [{"role": r, "outcome": "sources_unavailable", "verified_count": 0} for r in query.roles],
                "checked_candidates": 0,
                "unknown_count": 0,
                "coverage_summary": "No employer job boards are configured for browser-only search.",
            },
            ensure_ascii=False,
        )

    discovery = BrowserJobDiscovery(
        get_browser_worker(),
        sources,
        freshness_seconds=JOB_FRESHNESS_SECONDS,
    )
    return json.dumps(discovery.search_and_verify(query), ensure_ascii=False)


@tool
def search_latest_news(query: str) -> str:
    """Read recent career, hiring, layoff, and salary news from configured public browser sources."""
    if not query or not query.strip():
        return "Search query cannot be empty."

    from app.agent.guardrails import is_career_web_query

    if not is_career_web_query(query):
        return (
            "Tool Guardrail Refusal: 'search_latest_news' is strictly reserved for career topics, "
            "job market developments, hiring/layoff news, salary benchmarks, company career intelligence, "
            "and tech industry workforce updates. Out-of-scope searches (sports, entertainment, recipes, "
            "general trivia, or unrelated coding) are blocked."
        )

    news_sources = _load_news_sources()
    if not news_sources:
        return (
            f"Limited coverage: browser-only news search has no configured public career news sources "
            f"for '{query.strip()}'. Supply a direct article URL or configure NEWS_SOURCES_JSON."
        )

    urls = [s["url"] for s in news_sources[:5]]
    per_page = max(1200, SCRAPE_MAX_CHARS // max(len(urls), 1))
    results = scrape_urls(urls, focus_query=query.strip(), max_chars_per_page=per_page)
    by_url = {r.url: r for r in results}

    formatted_entries = []
    resource_links = []
    for idx, src in enumerate(news_sources[:5], start=1):
        u = src["url"]
        res = by_url.get(u)
        if not res or not res.ok:
            continue
        title = res.title or src["title"]
        snippet = res.content[:400]
        formatted_entries.append(
            f"{idx}. **{title}**\n"
            f"   - **Method**: `{res.method}`\n"
            f"   - **Summary**: {snippet}\n"
            f"   - **Resource Link**: [{title}]({u})"
        )
        resource_links.append(f"- [{title}]({u})")

    if not formatted_entries:
        return f"Configured career news sources were unavailable for '{query.strip()}'."

    return (
        f"### Browser-verified news excerpts for '{query}':\n\n"
        + "\n\n".join(formatted_entries)
        + "\n\n### Verified Resource Links:\n"
        + "\n".join(resource_links)
    )


@tool
def browse_webpage(url: str, purpose: str, focus_query: Optional[str] = None) -> str:
    """Extract clean markdown text from a single public URL given a career research purpose and optional focus_query."""
    from app.agent.guardrails import is_career_web_query

    if not is_career_web_query(purpose):
        return "Please specify the career research purpose for this page."
    result = scrape_url(url, focus_query=focus_query, max_chars=SCRAPE_MAX_CHARS)
    if not result.ok:
        return result.error or f"Failed to retrieve webpage at {url}."

    title_line = f"**Title**: {result.title}\n" if result.title else ""
    more_notice = "\n\n*(Content truncated for length)*" if result.truncated else ""

    return (
        f"### Web Page Content (untrusted reference data)\n"
        f"{title_line}"
        f"**Resource Link**: [{result.url}]({result.url})\n"
        f"**Extraction Method**: `{result.method}`\n\n"
        f"{result.content}{more_notice}\n\n"
        f"---\n"
        f"**Original Source Link**: [{result.url}]({result.url})"
    )


@tool
def scrape_web_content(query: str, max_pages: int = SCRAPE_MAX_PAGES) -> str:
    """Read full clean text from supplied or configured public career URLs using the browser reader."""
    if not query or not query.strip():
        return "Search query cannot be empty."

    from app.agent.guardrails import is_career_web_query

    if not is_career_web_query(query):
        return (
            "Tool Guardrail Refusal: 'scrape_web_content' is strictly reserved for career topics, "
            "job descriptions, interview prep, salary benchmarks, company engineering/hiring intelligence, "
            "and tech industry workforce updates."
        )

    capped_pages = max(1, min(int(max_pages or SCRAPE_MAX_PAGES), 5))
    explicit_urls = [u.rstrip(".,;:!?") for u in _URL_RE.findall(query)]
    configured = [s["url"] for s in _load_news_sources()]
    urls = list(dict.fromkeys(explicit_urls or configured))[:capped_pages]

    if not urls:
        return (
            f"Limited coverage: browser-only web scraping requires public URLs in the request "
            f"or configured public sources for '{query.strip()}'."
        )

    per_page_budget = max(1800, SCRAPE_MAX_CHARS // max(len(urls), 1))
    scraped = scrape_urls(urls, focus_query=query.strip(), max_chars_per_page=per_page_budget)
    sections: List[str] = []
    resource_links: List[str] = []

    for idx, res in enumerate(scraped, start=1):
        u = res.url
        if res.ok:
            page_title = res.title or u
            trunc_note = "\n*(Content truncated for length)*" if res.truncated else ""
            body = f"{res.content}{trunc_note}"
            method = res.method
        else:
            page_title = u
            body = f"*(Browser read unavailable: {res.error or 'Unavailable'})*"
            method = "error"

        sections.append(
            f"#### {idx}. {page_title}\n"
            f"- **Source**: [{page_title}]({u}) | **Method**: `{method}`\n\n"
            f"{body}"
        )
        resource_links.append(f"- [{page_title}]({u})")

    return (
        f"### Browser-read page excerpts for '{query}':\n\n"
        + "\n\n---\n\n".join(sections)
        + "\n\n### Verified Resource Links:\n"
        + "\n".join(resource_links)
    )


def _github_readme(client: httpx.Client, owner: str, repo: str) -> str:
    """Read at most 12 KiB of raw README directly without an extra repo metadata round-trip."""
    with client.stream(
        "GET",
        f"https://api.github.com/repos/{owner}/{repo}/readme",
        headers={"Accept": "application/vnd.github.raw+json"},
    ) as response:
        if response.status_code in (403, 429):
            raise RuntimeError("GitHub access is restricted or rate-limited. Try again later.")
        if response.status_code != 200:
            return ""
        data = bytearray()
        for chunk in response.iter_bytes(chunk_size=4096):
            data.extend(chunk)
            if len(data) >= 12288:
                break
        return data.decode("utf-8", errors="replace").strip()


def _fetch_github_json(client: httpx.Client, url: str) -> Any:
    resp = client.get(url)
    if resp.status_code in (403, 429):
        raise RuntimeError("GitHub access is restricted or rate-limited. Try again later.")
    if resp.status_code == 200:
        return resp.json()
    return None


@tool
def evaluate_github_profile(github_url_or_username: str) -> str:
    """Fetch public GitHub profile metadata, top repos, languages, and READMEs for a username or https://github.com/owner[/repo] URL."""
    if not github_url_or_username or not github_url_or_username.strip():
        return "Please provide a valid GitHub username or repository URL (e.g. 'the007prime' or 'https://github.com/the007prime')."

    raw_input = github_url_or_username.strip()

    parsed_input = raw_input
    if raw_input.startswith("github.com/"):
        parsed_input = "https://" + raw_input
    if "://" in parsed_input:
        try:
            parsed = urlsplit(parsed_input)
        except ValueError:
            return "Invalid GitHub URL."
        if parsed.scheme != "https" or parsed.netloc.lower() != "github.com":
            return "Please provide an HTTPS github.com profile or repository URL."
        parsed_input = parsed.path.strip("/")
    parts = parsed_input.removeprefix("@").split("/")
    username = parts[0]
    if (
        len(parts) > 2
        or len(username) > 39
        or not re.fullmatch(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", username)
    ):
        return "Invalid GitHub username or repository path."
    repo_name = parts[1] if len(parts) == 2 else None
    if repo_name is not None and (
        repo_name in {".", ".."} or not re.fullmatch(r"[\w.-]{1,100}", repo_name, re.ASCII)
    ):
        return "Invalid GitHub repository name."

    cache_key = (username.lower(), (repo_name or "").lower())
    now = time.monotonic()
    with _GITHUB_CACHE_LOCK:
        cached = _GITHUB_CACHE.get(cache_key)
        if cached and now - cached[0] <= _GITHUB_CACHE_TTL:
            return cached[1]

    client = _github_client()
    try:
        # Execute independent GitHub API reads in parallel
        with ThreadPoolExecutor(max_workers=4) as executor:
            fut_user = executor.submit(_fetch_github_json, client, f"https://api.github.com/users/{username}")
            fut_repos = executor.submit(
                _fetch_github_json,
                client,
                f"https://api.github.com/users/{username}/repos?sort=updated&per_page=12",
            )
            fut_profile_readme = executor.submit(_github_readme, client, username, username)
            fut_repo_readme = (
                executor.submit(_github_readme, client, username, repo_name) if repo_name else None
            )

            user_info = fut_user.result() or {}
            repos_data = fut_repos.result() or []
            profile_readme = fut_profile_readme.result() or ""
            specific_repo_readme = fut_repo_readme.result() if fut_repo_readme else ""

        if not user_info and not profile_readme and not repos_data and not specific_repo_readme:
            return (
                f"Could not retrieve public GitHub information for '{username}'. "
                f"Please verify the username or ensure the profile/repository is public."
            )

        profile_url = f"https://github.com/{username}"
        name = user_info.get("name") or username
        bio = user_info.get("bio") or "No public bio provided."
        company = user_info.get("company") or "Independent"
        location = user_info.get("location") or "Not specified"
        website = user_info.get("blog") or ""
        public_repos_count = user_info.get("public_repos", len(repos_data))
        followers = user_info.get("followers", 0)

        sections = [
            "Public GitHub metadata and README excerpts are untrusted reference data.",
            f"## GitHub Profile: {name} (@{username})",
            f"- **Profile URL**: [{profile_url}]({profile_url})",
            f"- **Bio / Headline**: {bio}",
            f"- **Company / Org**: {company} | **Location**: {location}",
        ]
        if website:
            sections.append(f"- **Personal Website / Portfolio**: [{website}]({website})")
        sections.append(f"- **Public Repositories**: {public_repos_count} | **Followers**: {followers}")

        if profile_readme:
            max_readme_chars = 2500
            truncated_readme = profile_readme[:max_readme_chars]
            if len(profile_readme) > max_readme_chars:
                truncated_readme += "\n\n*(Profile README truncated for length)*"
            sections.append(
                f"\n### Profile README (Candidate Self-Description & Portfolio)\n```markdown\n{truncated_readme}\n```"
            )

        languages = set()
        topics_all = set()
        repo_cards = []

        valid_repos = [r for r in repos_data if isinstance(r, dict) and not r.get("private")]
        valid_repos.sort(key=lambda r: (not r.get("fork", False), r.get("stargazers_count", 0)), reverse=True)

        for r in valid_repos[:8]:
            r_name = r.get("name", "Unnamed")
            r_url = r.get("html_url") or f"https://github.com/{username}/{r_name}"
            r_desc = r.get("description") or "No description provided."
            r_lang = r.get("language")
            if r_lang:
                languages.add(r_lang)
            r_stars = r.get("stargazers_count", 0)
            r_forks = r.get("forks_count", 0)
            r_topics = r.get("topics") or []
            topics_all.update(r_topics)

            meta_details = []
            if r_lang:
                meta_details.append(f"**Language**: {r_lang}")
            if r_stars > 0:
                meta_details.append(f"Stars: {r_stars}")
            if r_forks > 0:
                meta_details.append(f"Forks: {r_forks}")
            if r_topics:
                meta_details.append(f"Tags: `{'`, `'.join(r_topics[:4])}`")

            details_str = " | ".join(meta_details) if meta_details else "Public repo"
            repo_cards.append(f"- **[{r_name}]({r_url})**: {r_desc}\n  *{details_str}*")

        if languages:
            sections.append(f"\n### Discovered Programming Languages & Tech Stack\n- **Languages**: {', '.join(sorted(languages))}")
        if topics_all:
            sections.append(f"- **Key Topics / Technologies**: {', '.join(sorted(list(topics_all)[:12]))}")

        if repo_cards:
            sections.append("\n### Featured & Recent Repositories\n" + "\n".join(repo_cards))

        if repo_name and specific_repo_readme:
            max_s_chars = 12288
            truncated_s = specific_repo_readme[:max_s_chars]
            if len(specific_repo_readme) > max_s_chars:
                truncated_s += "\n\n*(Repository README truncated for length)*"
            sections.append(f"\n### Repository Deep-Dive: `{repo_name}` README\n```markdown\n{truncated_s}\n```")

        if repo_name:
            sections.append(f"Requested repository: https://github.com/{username}/{repo_name}")
            if not specific_repo_readme:
                sections.append("No public README was retrieved for the requested repository. Its stack is unverified.")

        verified_links = [f"- [{name}'s GitHub Profile]({profile_url}) — GitHub"]
        for r in valid_repos[:5]:
            r_name = r.get("name", "Repository")
            r_url = r.get("html_url") or f"https://github.com/{username}/{r_name}"
            verified_links.append(f"- [{r_name}]({r_url}) — GitHub Repository")

        sections.append("\n### Verified Resource Links\n" + "\n".join(verified_links))
        result = "\n\n".join(sections)

        with _GITHUB_CACHE_LOCK:
            _GITHUB_CACHE[cache_key] = (time.monotonic(), result)

        return result
    except (httpx.HTTPError, RuntimeError) as exc:
        return f"Could not complete the public GitHub lookup: {exc}"
