import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
from bs4 import BeautifulSoup
from langchain_core.tools import tool

from app.agent.tools.scraper import (
    fetch_public_page,
    render_job_page,
    scrape_url,
    scrape_urls,
)
from app.agent.tools.job_listings import find_listings
from app.config import FIRECRAWL_API_KEY, GITHUB_READ_TOKEN, SCRAPE_MAX_CHARS, SCRAPE_MAX_PAGES

# 5-minute TTL cache for GitHub profile/repo lookups
_GITHUB_CACHE_TTL = 300.0
_GITHUB_CACHE: Dict[Tuple[str, str], Tuple[float, str]] = {}
_GITHUB_CACHE_LOCK = threading.Lock()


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


def _search_duckduckgo_pkg(query: str, max_results: int = 5, prefer_news: bool = True) -> List[Dict[str, str]]:
    """Attempt search using ddgs (preferred) or legacy duckduckgo_search package."""
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS

    try:
        ddgs_ctx = DDGS(timeout=5)
    except TypeError:
        ddgs_ctx = DDGS()

    with ddgs_ctx as ddgs:
        results: List[Dict[str, Any]] = []
        if prefer_news:
            try:
                results = list(ddgs.news(query, max_results=max_results, backend="duckduckgo"))
            except TypeError:
                results = list(ddgs.news(query, max_results=max_results))
            except Exception:
                results = []

        if not results:
            try:
                results = list(ddgs.text(query, max_results=max_results, backend="duckduckgo"))
            except TypeError:
                results = list(ddgs.text(query, max_results=max_results))

        parsed: List[Dict[str, str]] = []
        for r in results:
            title = r.get("title", "Untitled")
            url = r.get("url") or r.get("href", "")
            snippet = r.get("body") or r.get("snippet", "")
            date = r.get("date", "Recent")
            source = r.get("source", "Web")
            if url:
                parsed.append({
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "date": date,
                    "source": source,
                })
        return parsed


def _search_httpx_fallback(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Fallback search using httpx to scrape DuckDuckGo HTML directly without extra dependencies."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    url = "https://html.duckduckgo.com/html/"
    parsed: List[Dict[str, str]] = []

    with httpx.Client(timeout=5.0, follow_redirects=True, headers=headers) as client:
        resp = client.post(url, data={"q": query})
        if resp.status_code != 200:
            return parsed

        soup = BeautifulSoup(resp.text, "html.parser")
        for card in soup.select(".result"):
            anchor = card.select_one("a.result__a[href]")
            if not anchor:
                continue
            target = urljoin(url, anchor["href"])
            parts = urlsplit(target)
            if parts.hostname in {"duckduckgo.com", "html.duckduckgo.com"}:
                target = parse_qs(parts.query).get("uddg", [""])[0]
            if urlsplit(target).scheme not in {"http", "https"}:
                continue
            snippet = card.select_one(".result__snippet")
            parsed.append({
                "title": anchor.get_text(" ", strip=True),
                "url": target,
                "snippet": snippet.get_text(" ", strip=True) if snippet else "",
                "date": "Recent",
                "source": "Web Search",
            })
            if len(parsed) == max_results:
                break

    return parsed


def _search_tavily(query: str, max_results: int = 5, prefer_news: bool = True) -> List[Dict[str, str]]:
    """Attempt search using Tavily API if key is present."""
    from tavily import TavilyClient

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY not set")

    client = TavilyClient(api_key=api_key)
    res = client.search(query=query, topic="news" if prefer_news else "general", max_results=max_results)
    parsed: List[Dict[str, str]] = []
    for r in res.get("results", []):
        parsed.append({
            "title": r.get("title", "Untitled"),
            "url": r.get("url", ""),
            "snippet": r.get("content", ""),
            "date": r.get("published_date", "Recent"),
            "source": "Tavily News" if prefer_news else "Tavily Search",
        })
    return parsed


def _search_firecrawl(query: str, max_results: int = 5, prefer_news: bool = True) -> List[Dict[str, str]]:
    """Attempt web search via Firecrawl /v1/search when FIRECRAWL_API_KEY is configured."""
    api_key = os.getenv("FIRECRAWL_API_KEY") or FIRECRAWL_API_KEY
    if not api_key:
        raise ValueError("FIRECRAWL_API_KEY not set")

    payload: Dict[str, Any] = {"query": query, "limit": max_results}
    if prefer_news:
        payload["tbs"] = "qdr:m"

    with httpx.Client(timeout=6.0, follow_redirects=True) as client:
        resp = client.post(
            "https://api.firecrawl.dev/v1/search",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
        resp.raise_for_status()
        body = resp.json()

    items = body.get("data") or []
    parsed: List[Dict[str, str]] = []
    for item in items[:max_results]:
        if not isinstance(item, dict):
            continue
        url = item.get("url") or ""
        if not url:
            continue
        parsed.append({
            "title": item.get("title") or "Untitled",
            "url": url,
            "snippet": item.get("description") or item.get("markdown", "")[:300],
            "date": "Recent",
            "source": "Firecrawl News" if prefer_news else "Firecrawl Search",
        })
    return parsed


_NOISY_NEWS_HOSTS = {"sports.yahoo.com", "espn.com", "tmz.com"}


def _run_web_search(query: str, max_results: int = 5, prefer_news: bool = True) -> Tuple[List[Dict[str, str]], List[str]]:
    """Run the search waterfall.
    For general/ATS job search (`prefer_news=False`): Tavily -> Firecrawl -> DDGS -> httpx.
    For news/trends (`prefer_news=True`): Tavily -> DDGS (filtered) -> Firecrawl -> httpx.
    """
    articles: List[Dict[str, str]] = []
    error_notes: List[str] = []

    if os.getenv("TAVILY_API_KEY"):
        try:
            articles = _search_tavily(query, max_results=max_results, prefer_news=prefer_news)
        except Exception as e:
            error_notes.append(f"Tavily search notice: {e}")

    has_firecrawl = bool(os.getenv("FIRECRAWL_API_KEY") or FIRECRAWL_API_KEY)
    if not articles and not prefer_news and has_firecrawl:
        try:
            articles = _search_firecrawl(query, max_results=max_results, prefer_news=False)
        except Exception as e:
            error_notes.append(f"Firecrawl search notice: {e}")

    if not articles:
        try:
            raw_ddgs = _search_duckduckgo_pkg(query, max_results=max_results, prefer_news=prefer_news)
            if prefer_news:
                articles = [
                    a for a in raw_ddgs
                    if urlsplit(a.get("url", "")).hostname not in _NOISY_NEWS_HOSTS
                ]
            else:
                articles = raw_ddgs
        except Exception as e:
            error_notes.append(f"DDGS search notice: {e}")

    if not articles and prefer_news and has_firecrawl:
        try:
            articles = _search_firecrawl(query, max_results=max_results, prefer_news=True)
        except Exception as e:
            error_notes.append(f"Firecrawl search notice: {e}")

    if not articles:
        try:
            articles = _search_httpx_fallback(query, max_results=max_results)
        except Exception as e:
            error_notes.append(f"HTTP search fallback notice: {e}")

    return articles, error_notes


@tool
def search_job_listings(roles: List[str], location: str = "") -> str:
    """Find verified job openings for 1-4 roles and optional location/remote filter. Returns JSON listings with match rank and location eligibility."""
    gh_boards = [t.strip() for t in os.getenv("GREENHOUSE_BOARD_TOKENS", "").split(",") if t.strip()]
    lever_boards = [t.strip() for t in os.getenv("LEVER_BOARD_TOKENS", "").split(",") if t.strip()]
    ashby_boards = [t.strip() for t in os.getenv("ASHBY_BOARD_TOKENS", "").split(",") if t.strip()]
    render = render_job_page if FIRECRAWL_API_KEY else None
    return json.dumps(
        find_listings(
            roles,
            location,
            _run_web_search,
            fetch_public_page,
            gh_boards,
            render,
            lever_tokens=lever_boards,
            ashby_tokens=ashby_boards,
        ),
        ensure_ascii=False,
    )


@tool
def search_latest_news(query: str) -> str:
    """Search recent career, hiring, layoff, and salary news. Returns titles, summaries, and verified URLs."""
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

    articles, error_notes = _run_web_search(query.strip(), max_results=5, prefer_news=True)

    if not articles:
        details = f" (Details: {'; '.join(error_notes)})" if error_notes else ""
        return f"No recent news or web results found for '{query}'{details}."

    formatted_entries = []
    resource_links = []

    for idx, item in enumerate(articles, start=1):
        title = item["title"] or f"Resource {idx}"
        url = item["url"]
        snippet = item["snippet"] or "No detailed description available."
        date = item["date"]
        source = item["source"]

        formatted_entries.append(
            f"{idx}. **{title}**\n"
            f"   - **Source/Date**: {source} ({date})\n"
            f"   - **Summary**: {snippet}\n"
            f"   - **Resource Link**: [{title}]({url})"
        )
        resource_links.append(f"- [{title}]({url}) — {source} ({date})")

    results_text = "\n\n".join(formatted_entries)
    links_section = "\n".join(resource_links)

    return (
        f"### Untrusted search results for '{query}':\n\n"
        f"{results_text}\n\n"
        f"### Verified Resource Links:\n"
        f"{links_section}"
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
    """Search and scrape full clean text from up to max_pages public career pages when snippets are insufficient."""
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
    articles, error_notes = _run_web_search(query.strip(), max_results=capped_pages, prefer_news=False)
    if not articles:
        details = f" (Details: {'; '.join(error_notes)})" if error_notes else ""
        return f"No web pages found to scrape for '{query}'{details}."

    urls = [a["url"] for a in articles if a.get("url")]
    if not urls:
        return f"Search returned no valid URLs to scrape for '{query}'."

    per_page_budget = max(1800, SCRAPE_MAX_CHARS // max(len(urls), 1))
    scraped = scrape_urls(urls, focus_query=query.strip(), max_chars_per_page=per_page_budget)
    scraped_by_url = {r.url: r for r in scraped}

    sections: List[str] = []
    resource_links: List[str] = []

    for idx, item in enumerate(articles, start=1):
        u = item["url"]
        search_title = item.get("title") or f"Resource {idx}"
        source = item.get("source") or "Web"
        date = item.get("date") or "Recent"
        snippet = item.get("snippet") or ""

        res = scraped_by_url.get(u)
        if res and res.ok:
            page_title = res.title or search_title
            trunc_note = "\n*(Content truncated for length)*" if res.truncated else ""
            body = f"{res.content}{trunc_note}"
            method = res.method
        else:
            page_title = search_title
            fallback_reason = res.error if res and res.error else "Scrape unavailable"
            body = f"{snippet}\n*(Scraped fallback to search snippet: {fallback_reason})*"
            method = "snippet_fallback"

        sections.append(
            f"#### {idx}. {page_title}\n"
            f"- **Source**: [{page_title}]({u}) — {source} ({date}) | **Method**: `{method}`\n\n"
            f"{body}"
        )
        resource_links.append(f"- [{page_title}]({u}) — {source} ({date})")

    return (
        f"### Untrusted page excerpts for '{query}':\n\n"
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
