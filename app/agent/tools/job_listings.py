"""Discover individual vacancies and verify their titles against publisher metadata."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup

# Groups are deliberately narrow. Unknown titles still support exact matching.
RELATED = (
    ("ai engineer", "ai application engineer", "llm engineer", "generative ai engineer", "rag engineer"),
    ("backend engineer", "backend developer", "software engineer backend", "backend software engineer"),
    ("frontend engineer", "frontend developer", "software engineer frontend", "frontend software engineer"),
    ("full stack engineer", "full stack developer"),
    ("site reliability engineer", "sre"),
    ("machine learning engineer", "ml engineer", "machine learning developer"),
    ("software engineer", "software developer"),
    ("data analyst", "data analytics analyst"),
    ("registered nurse", "rn"),
)
MODIFIERS = {"junior", "senior", "jr", "sr", "staff", "principal", "lead", "associate",
             "entry", "level", "intern", "internship", "i", "ii", "iii", "iv", "remote"}


def normalize(title):
    text = re.sub(r"\bmachine[ -]learning\b", "ml", title.casefold())
    text = re.sub(r"\bsr\b", "senior", text)
    text = re.sub(r"\bjr\b", "junior", text)
    text = re.sub(r"\bartificial intelligence\b", "ai", text)
    text = re.sub(r"\b(front|back)[ -]end\b", r"\1end", text)
    text = re.sub(r"\bfull[ -]?stack\b", "full stack", text)
    return " ".join(re.findall(r"[\w+#]+", text))


def match_rank(role, title):
    wanted, actual = normalize(role).split(), normalize(title).split()
    if not wanted or not set(wanted).difference(MODIFIERS):
        return None
    required = set(wanted) & MODIFIERS
    if not required.issubset(actual):
        return None
    base = " ".join(w for w in wanted if w not in MODIFIERS)
    candidate = " ".join(w for w in actual if w not in MODIFIERS)
    if candidate == base:
        return 0
    for group in RELATED:
        names = {normalize(name) for name in group}
        if base in names and candidate in names:
            return 1
    return None


def postings(value):
    if isinstance(value, list):
        for item in value:
            yield from postings(item)
    elif isinstance(value, dict):
        types = value.get("@type", [])
        if isinstance(types, str):
            types = [types]
        if isinstance(types, list) and "JobPosting" in types:
            yield value
        for key in ("@graph", "mainEntity"):
            if key in value:
                yield from postings(value[key])


def still_open(expiry, now):
    if expiry is None:
        return True
    try:
        if len(expiry) == 10:
            return date.fromisoformat(expiry) >= now.date()
        dt = datetime.fromisoformat(expiry.replace("Z", "+00:00"))
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)) >= now
    except (ValueError, TypeError, AttributeError):
        return False


def listing_from_page(url, html, roles, now):
    jobs = []
    soup = BeautifulSoup(html, "html.parser")
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            jobs.extend(postings(json.loads(script.get_text())))
        except (ValueError, RecursionError):
            continue
    if len(jobs) != 1:
        return None
    job = jobs[0]
    title = job.get("title")
    if not isinstance(title, str) or not still_open(job.get("validThrough"), now):
        return None
    matches = [(rank, role) for role in roles if (rank := match_rank(role, title)) is not None]
    if not matches:
        return None
    rank, role = min(matches)
    employer = job.get("hiringOrganization")
    parts = urlsplit(url)
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith("utm_") and k != "gh_src"]
    link = urlunsplit(parts._replace(fragment="", query=urlencode(query)))
    return {"title": title, "employer": employer.get("name") if isinstance(employer, dict) else None,
            "url": link, "requested_role": role, "match": "related" if rank else "exact"}


def find_listings(roles, location, search, fetch):
    roles = list(dict.fromkeys(r.strip() for r in roles if r.strip()))
    if not 1 <= len(roles) <= 4 or any(len(role) > 90 for role in roles) or len(location) > 100:
        return {"status": "Specify one to four concise job titles and an optional location.", "listings": []}
    urls = {}
    search_errors = False
    for role in roles:
        base = " ".join(w for w in normalize(role).split() if w not in MODIFIERS)
        aliases = next((group for group in RELATED if base in map(normalize, group)), ())
        terms = list(dict.fromkeys((role, *aliases)))
        titles = " OR ".join(f'"{term}"' for term in terms)
        hits, errors = search(f'({titles}) {location} job opening apply', max_results=8, prefer_news=False)
        search_errors |= bool(errors and not hits)
        for hit in hits[:8]:
            if hit.get("url"):
                urls[hit["url"]] = None

    now = datetime.now(timezone.utc)

    def inspect(url):
        try:
            final_url, html = fetch(url)
            return listing_from_page(final_url, html, roles, now)
        except (ValueError, OSError, RuntimeError, httpx.HTTPError, httpx.InvalidURL):
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        unique = {item["url"]: item for item in pool.map(inspect, urls) if item}
    listings = sorted(unique.values(), key=lambda x: x["match"] != "exact")
    status = "Matches found" if listings else "No matching postings could be verified"
    if search_errors:
        status += ". Search was unavailable for one or more roles"
    return {"status": status, "listings": listings}
