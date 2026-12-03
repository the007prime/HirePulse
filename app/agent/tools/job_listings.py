"""Discover individual vacancies and verify their titles against publisher metadata."""
import json
import re
import time
from html import unescape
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
    text = re.sub(r"\b(?:entry[ -]level|graduate|i)\b", "junior", text)
    text = re.sub(r"\binternship\b", "intern", text)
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


def canonical_url(url):
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
        return ""
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith("utm_") and k != "gh_src"]
    return urlunsplit(parts._replace(fragment="", query=urlencode(query)))


def best_match(roles, title, description=""):
    if not isinstance(title, str):
        return None
    matches = [(rank, role) for role in roles if (rank := match_rank(role, title)) is not None]
    if matches:
        return min(matches)
    # A specialization suffix alone cannot establish RAG duties.
    if re.search(r"\b(?:rag|retrieval.augmented generation)\b", description, re.I):
        stem = re.sub(r"[,:( -]+(?:retrieval|rag)\)?$", "", title, flags=re.I)
        matches = [(1, role) for role in roles if "rag" in normalize(role).split()
                   and match_rank(role, stem) is not None]
    return min(matches) if matches else None


def location_verdict(request, evidence):
    if not request.strip():
        return "not requested"
    wanted = set(re.findall(r"\w+", request.casefold())) - {"from", "in", "based", "only"}
    words = set(re.findall(r"\w+", evidence.casefold()))
    remote = "remote" in wanted
    geography = wanted - {"remote"}
    if remote and re.search(r"\b(on[ -]?site|hybrid|not remote)\b", evidence, re.I):
        return "excluded"
    # Explicit restrictions override any incidental geographic references.
    restricted = re.search(r"\b(us|usa|united states|uk|india|canada)[ -]+only\b", evidence, re.I)
    if restricted and geography and not geography.intersection(restricted[1].lower().split()):
        return "excluded"
    if geography and re.search(r"\b(?:except|excluding)\s+" + re.escape(" ".join(sorted(geography))) + r"\b", evidence, re.I):
        return "excluded"
    if remote and "remote" not in words:
        return "unconfirmed"
    if geography <= words or (remote and words.intersection({"worldwide", "globally"})):
        return "confirmed"
    return "unconfirmed"


def make_listing(url, title, employer, roles, location, evidence, description=""):
    match = best_match(roles, title, description)
    verdict = location_verdict(location, evidence)
    link = canonical_url(url)
    if not match or not link or verdict == "excluded":
        return None
    rank, role = match
    return {"url": link, "title": title, "employer": employer, "requested_role": role,
            "match": "related" if rank else "exact", "location": evidence or None, "eligibility": verdict}


def location_names(value):
    if isinstance(value, list):
        return ", ".join(filter(None, (location_names(item) for item in value)))
    if isinstance(value, dict):
        parts = ("name", "address", "addressLocality", "addressRegion", "addressCountry")
        return ", ".join(filter(None, (location_names(value.get(key)) for key in parts)))
    return value if isinstance(value, str) else ""


def page_postings(soup):
    jobs = []
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            jobs.extend(postings(json.loads(script.get_text())))
        except (ValueError, RecursionError):
            continue
    return jobs


def listing_from_records(url, jobs, roles, now, location):
    if len(jobs) != 1:
        return None
    job = jobs[0]
    title = job.get("title")
    if not isinstance(title, str) or not still_open(job.get("validThrough"), now):
        return None
    employer = job.get("hiringOrganization")
    remote = str(job.get("jobLocationType", "")).upper() == "TELECOMMUTE"
    geography = job.get("applicantLocationRequirements") if remote else job.get("jobLocation")
    places = location_names(geography)
    evidence = " ".join(filter(None, ["Remote" if remote else "", places]))
    return make_listing(url, title, employer.get("name") if isinstance(employer, dict) else None,
                        roles, location, evidence, BeautifulSoup(str(job.get("description", "")), "html.parser").get_text(" "))


def individual_posting_url(url):
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if path.rsplit("/", 1)[-1].lower() in {"search", "all", "list", "openings"}:
        return False
    if parts.hostname in {"jobs.lever.co", "jobs.eu.lever.co", "jobs.ashbyhq.com"}:
        return bool(re.fullmatch(r"/[^/]+/[a-f0-9-]{32,36}", path, re.I))
    return bool(re.search(r"/(?:jobs?|careers?|positions?|postings?|vacancies)/[^/]+", path, re.I))


def rendered_listing(url, html, roles, now, location):
    soup = BeautifulSoup(html, "html.parser")
    jobs = page_postings(soup)
    if jobs:
        return listing_from_records(url, jobs, roles, now, location)
    # For pages without JSON-LD, require a single job heading and an application action.
    headings = soup.find_all("h1")
    if len(headings) != 1:
        return None
    for elem in soup(["script", "style", "nav", "footer"]):
        elem.decompose()
    body = soup.get_text(" ", strip=True)
    if re.search(r"no longer (?:accepting|available)|position (?:has been|is) filled|posting (?:has )?expired", body, re.I):
        return None
    if not any(re.fullmatch(r"apply(?: now| here| for this (?:job|role|position))?", el.get_text(" ", strip=True), re.I)
               for el in soup.select("a[href], button:not([disabled])")):
        return None
    employer = soup.select_one('[itemprop="hiringOrganization"], meta[property="og:site_name"]')
    place = soup.select_one('[itemprop="jobLocation"]')
    return make_listing(url, headings[0].get_text(" ", strip=True),
                        (employer.get("content") or employer.get_text(" ", strip=True)) if employer else None,
                        roles, location, place.get_text(" ", strip=True) if place else "", body)


def greenhouse_board(url):
    parts = urlsplit(url)
    if parts.hostname in {"boards.greenhouse.io", "job-boards.greenhouse.io"}:
        token = parts.path.strip("/").split("/")[0]
        if re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", token) and token != "embed":
            return f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs"
    return None


def find_listings(roles, location, search, fetch, board_tokens=(), render=None):
    roles = list(dict.fromkeys(r.strip() for r in roles if r.strip()))
    if not 1 <= len(roles) <= 4 or any(len(role) > 90 for role in roles) or len(location) > 100:
        return {"status": "Specify one to four concise job titles and an optional location.", "listings": []}

    # Bound discovery separately from page downloads. Finish an in-flight batch on timeout.
    deadline = time.monotonic() + 25
    now = datetime.now(timezone.utc)
    visited = set()
    unique = {}
    failed = set()
    rendered = set()

    def read(url):
        try:
            return fetch(url)
        except (ValueError, OSError, RuntimeError, httpx.HTTPError, httpx.InvalidURL):
            return url, ""

    def batch(pool, urls):
        candidates = [url for url in dict.fromkeys(urls) if url and url not in visited][:24 - len(visited)]
        for offset in range(0, len(candidates), 4):
            if time.monotonic() >= deadline:
                break
            chunk = candidates[offset:offset + 4]
            visited.update(chunk)
            yield from zip(chunk, pool.map(read, chunk))

    def record(item):
        if item:
            unique[item["url"]] = item

    with ThreadPoolExecutor(max_workers=4) as pool:
        for targeted in (False, True):
            for role in roles:
                if time.monotonic() >= deadline or len(visited) >= 24:
                    break
                if targeted and (role in failed or sum(x["eligibility"] != "unconfirmed"
                        for x in unique.values() if x["requested_role"] == role) >= 5):
                    continue
                base = " ".join(w for w in normalize(role).split() if w not in MODIFIERS)
                aliases = next((group for group in RELATED if base in map(normalize, group)), ())
                terms = " OR ".join(f'"{t}"' for t in dict.fromkeys((role, *aliases)))
                scope = "site:job-boards.greenhouse.io" if targeted else "job opening apply"
                hits, errors = search(f"({terms}) {location} {scope}", max_results=8, prefer_news=False)
                if errors and not hits:
                    failed.add(role)
                urls = [f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs"
                        for token in board_tokens[:4] if re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", token)]
                for hit in hits[:8]:
                    try:
                        url = canonical_url(hit.get("url") or "")
                        urls.append(greenhouse_board(url) or url)
                    except ValueError:
                        continue
                details = {}
                for source, (final_url, body) in batch(pool, urls):
                    if not body:
                        continue
                    if urlsplit(source).hostname != "boards-api.greenhouse.io":
                        jobs = page_postings(BeautifulSoup(body, "html.parser"))
                        if jobs:
                            record(listing_from_records(final_url, jobs, roles, now, location))
                        elif (render and final_url not in rendered and len(rendered) < 3
                              and time.monotonic() + 1 < deadline and individual_posting_url(final_url)):
                            rendered.add(final_url)
                            rendered_url, html = render(final_url, deadline - time.monotonic())
                            if html:
                                record(rendered_listing(rendered_url, html, roles, now, location))
                        continue
                    try:
                        board = json.loads(body)
                    except ValueError:
                        continue
                    for job in board.get("jobs", []) if isinstance(board, dict) else []:
                        if not isinstance(job, dict) or not isinstance(job.get("id"), int):
                            continue
                        title = job.get("title")
                        if location_verdict(location, location_names(job.get("location"))) == "excluded":
                            continue
                        if isinstance(title, str) and (best_match(roles, title) or
                                best_match(roles, re.sub(r"[,:( -]+retrieval\)?$", "", title, flags=re.I))):
                            details[f"{source}/{job['id']}"] = job["id"]
                for source, (_, body) in batch(pool, details):
                    try:
                        job = json.loads(body)
                        if not isinstance(job, dict) or job.get("id") != details[source]:
                            continue
                        place = location_names(job.get("location"))
                        description = BeautifulSoup(unescape(str(job.get("content", ""))), "html.parser").get_text(" ")
                        record(make_listing(job.get("absolute_url") or "", job.get("title"), job.get("company_name"),
                                            roles, location, place, description))
                    except (TypeError, ValueError):
                        continue

    listings = sorted(unique.values(), key=lambda x: (x["eligibility"] == "unconfirmed", x["match"] != "exact"))
    status = "Matches found" if listings else "No matching postings could be verified"
    if failed:
        status += ". Search was unavailable for one or more roles"
    shortlist = []
    for role in roles:
        shortlist.extend([item for item in listings if item["requested_role"] == role][:5])
    return {"status": status, "listings": shortlist}
