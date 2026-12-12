"""Discover individual vacancies (ATS-first: Greenhouse, Lever, Ashby) and verify titles & locations."""
import json
import re
import time
from html import unescape
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from bs4 import BeautifulSoup

# Groups are deliberately narrow. Unknown titles still support exact/token matching.
RELATED = (
    ("ai engineer", "ai application engineer", "llm engineer", "generative ai engineer",
     "rag engineer", "ai ml engineer", "ml ai engineer", "applied ai engineer"),
    ("backend engineer", "backend developer", "software engineer backend", "backend software engineer",
     "python backend engineer", "backend python engineer"),
    ("frontend engineer", "frontend developer", "software engineer frontend", "frontend software engineer"),
    ("full stack engineer", "full stack developer", "full stack software engineer",
     "software engineer full stack"),
    ("site reliability engineer", "sre"),
    ("machine learning engineer", "ml engineer", "machine learning developer", "ai ml engineer", "ml ai engineer"),
    ("software engineer", "software developer"),
    ("data analyst", "data analytics analyst"),
    ("registered nurse", "rn"),
)

SENIORITY_MODIFIERS = {
    "junior", "senior", "jr", "sr", "staff", "principal", "lead", "associate",
    "entry", "level", "intern", "internship", "i", "ii", "iii", "iv",
}
MODIFIERS = SENIORITY_MODIFIERS | {"remote"}

# Canonical geographic aliases (multi-word & single-word)
GEO_SYNONYMS: dict[str, set[str]] = {
    "us": {"us", "usa", "united states", "united states of america", "u.s.", "u.s.a."},
    "uk": {"uk", "united kingdom", "britain", "great britain", "u.k.", "england"},
    "india": {"india"},
    "bengaluru": {"bengaluru", "bangalore"},
    "mumbai": {"mumbai", "bombay"},
    "san francisco": {"san francisco", "sf", "bay area"},
    "new york": {"new york", "nyc", "new york city"},
    "california": {"california", "ca"},
    "canada": {"canada"},
    "germany": {"germany", "deutschland"},
    "europe": {"europe", "eu", "emea"},
    "singapore": {"singapore", "sg"},
    "australia": {"australia", "au"},
}

# Reverse lookup for fast canonicalization
_ALIAS_TO_CANON: dict[str, str] = {}
for _canon, _aliases in GEO_SYNONYMS.items():
    for _alias in _aliases:
        _ALIAS_TO_CANON[_alias] = _canon

_MULTI_WORD_ALIASES = sorted(
    [a for a in _ALIAS_TO_CANON if " " in a or "." in a],
    key=len,
    reverse=True,
)

EXCLUDED_AGGREGATOR_FILTER = (
    "-site:linkedin.com -site:indeed.com -site:glassdoor.com "
    "-site:wellfound.com -site:crossover.com"
)


def normalize(title: str) -> str:
    text = title.casefold()
    text = re.sub(r"\bmachine[ -]learning\b", "ml", text)
    text = re.sub(r"\bartificial intelligence\b", "ai", text)
    text = re.sub(r"\bai\s*/\s*ml\b", "ai ml", text)
    text = re.sub(r"\bml\s*/\s*ai\b", "ml ai", text)
    text = re.sub(r"\bsr\.?\b", "senior", text)
    text = re.sub(r"\bjr\.?\b", "junior", text)
    text = re.sub(r"\b(front|back)[ -]end\b", r"\1end", text)
    text = re.sub(r"\bfull[ -]?stack\b", "full stack", text)
    text = re.sub(r"\b(?:entry[ -]level|graduate|i)\b", "junior", text)
    text = re.sub(r"\binternship\b", "intern", text)
    return " ".join(re.findall(r"[\w+#]+", text))


def _strip_modifiers(tokens: list[str]) -> list[str]:
    return [w for w in tokens if w not in MODIFIERS]


def match_rank(role: str, title: str) -> int | None:
    """Return 0 for exact match, 1 for related match, or None if not a match."""
    wanted = normalize(role).split()
    actual = normalize(title).split()
    if not wanted or not set(wanted).difference(MODIFIERS):
        return None

    required = set(wanted) & MODIFIERS
    if not required.issubset(actual):
        return None

    actual_seniority = set(actual) & SENIORITY_MODIFIERS
    extra_seniority = actual_seniority - required

    base_tokens = _strip_modifiers(wanted)
    cand_tokens = _strip_modifiers(actual)
    base = " ".join(base_tokens)
    candidate = " ".join(cand_tokens)

    if candidate == base:
        # Unrequested seniority modifier (e.g. Senior Backend Engineer for Backend Engineer) -> related
        return 1 if extra_seniority else 0

    for group in RELATED:
        names = {normalize(name) for name in group}
        if base in names and candidate in names:
            return 1

    # Specialization/token-set matching for common SWE variants:
    # e.g. "Software Engineer, AI" -> "AI Engineer", "Software Engineer - Retrieval" -> "RAG Engineer"
    base_set = set(base_tokens)
    cand_set = set(cand_tokens)
    role_nouns = {"engineer", "developer", "scientist", "architect"}
    base_spec = base_set - role_nouns - {"software"}
    cand_spec = cand_set - role_nouns - {"software"}

    # Do not match management/sales roles when engineer/developer was requested
    disqualifiers = {"manager", "director", "vp", "sales", "recruiter", "marketing", "designer", "analyst"}
    if (cand_set & disqualifiers) and not (base_set & disqualifiers):
        return None

    if base_spec and (cand_set & role_nouns) and (base_set & role_nouns):
        if base_spec <= cand_spec:
            return 1
        # Check cross-specialization aliases (e.g. retrieval <-> rag, llm <-> ai)
        spec_aliases = {
            "ai": {"ai", "llm", "genai", "generative", "ml"},
            "ml": {"ml", "ai"},
            "rag": {"rag", "retrieval"},
            "full": {"full"},
            "stack": {"stack"},
        }
        if all(bool(spec_aliases.get(tok, {tok}) & cand_spec) for tok in base_spec):
            # Ensure "full stack" matches both "full" and "stack"
            if len(base_spec) >= 1 and (len(cand_spec - base_spec) <= 2):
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


def canonical_url(url: str) -> str:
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
    if re.search(r"\b(?:rag|retrieval.augmented generation)\b", description, re.I):
        stem = re.sub(r"[,:( -]+(?:retrieval|rag)\)?$", "", title, flags=re.I)
        matches = [
            (1, role)
            for role in roles
            if "rag" in normalize(role).split() and match_rank(role, stem) is not None
        ]
    return min(matches) if matches else None


def _extract_geo_tokens(text: str) -> set[str]:
    """Extract normalized canonical geographic tokens from a location string."""
    lower = text.casefold()
    found: set[str] = set()
    consumed = lower
    for phrase in _MULTI_WORD_ALIASES:
        if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", consumed):
            found.add(_ALIAS_TO_CANON[phrase])
            consumed = re.sub(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", " ", consumed)

    stopwords = {"from", "in", "based", "only", "the", "of", "and", "or", "remote", "hybrid", "onsite", "on", "site"}
    for tok in re.findall(r"\w+", consumed):
        if tok in stopwords:
            continue
        found.add(_ALIAS_TO_CANON.get(tok, tok))
    return found


def _expand_geo_aliases(canon_tokens: set[str]) -> set[str]:
    expanded = set(canon_tokens)
    for tok in canon_tokens:
        if tok in GEO_SYNONYMS:
            expanded.update(GEO_SYNONYMS[tok])
    return expanded


def location_verdict(request: str, evidence: str) -> str:
    if not request or not request.strip():
        return "not requested"

    req_words = set(re.findall(r"\w+", request.casefold()))
    ev_words = set(re.findall(r"\w+", (evidence or "").casefold()))
    remote = "remote" in req_words
    geography = _extract_geo_tokens(request)
    ev_geo = _extract_geo_tokens(evidence or "")

    if remote and re.search(r"\b(on[ -]?site|hybrid|not remote)\b", evidence or "", re.I):
        return "excluded"

    # Explicit country/region restriction ("US only", "United States only", "India only", etc.)
    restricted = re.search(
        r"\b(us|usa|u\.s\.|united states(?: of america)?|uk|u\.k\.|united kingdom|india|canada|europe|eu|australia|germany)[ -]+only\b",
        evidence or "",
        re.I,
    )
    if restricted and geography:
        restricted_geo = _extract_geo_tokens(restricted.group(1))
        if restricted_geo and not geography.intersection(restricted_geo):
            return "excluded"

    # Explicit exclusions ("except California", "excluding India", etc.)
    if geography:
        for exc_match in re.finditer(r"\b(?:except|excluding)\s+([a-zA-Z0-9 ,.&/-]{2,60})", evidence or "", re.I):
            excluded_geo = _extract_geo_tokens(exc_match.group(1))
            if geography.intersection(excluded_geo):
                return "excluded"

    if remote and "remote" not in ev_words and not ev_words.intersection({"worldwide", "globally", "anywhere"}):
        return "unconfirmed"

    if not geography:
        return "confirmed" if (not remote or "remote" in ev_words) else "unconfirmed"

    if geography <= ev_geo or (remote and ev_words.intersection({"worldwide", "globally", "anywhere"})):
        return "confirmed"

    return "unconfirmed"


def make_listing(url, title, employer, roles, location, evidence, description=""):
    match = best_match(roles, title, description)
    verdict = location_verdict(location, evidence)
    link = canonical_url(url)
    if not match or not link or verdict == "excluded":
        return None
    rank, role = match
    item = {
        "url": link,
        "title": title,
        "employer": employer,
        "requested_role": role,
        "match": "related" if rank else "exact",
        "location": evidence or None,
        "eligibility": verdict,
    }
    clean_desc = " ".join((description or "").split())
    if clean_desc:
        item["snippet"] = clean_desc[:140] + ("..." if len(clean_desc) > 140 else "")
    return item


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
    return make_listing(
        url,
        title,
        employer.get("name") if isinstance(employer, dict) else None,
        roles,
        location,
        evidence,
        BeautifulSoup(str(job.get("description", "")), "html.parser").get_text(" "),
    )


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
    headings = soup.find_all("h1")
    if len(headings) != 1:
        return None
    for elem in soup(["script", "style", "nav", "footer"]):
        elem.decompose()
    body = soup.get_text(" ", strip=True)
    if re.search(r"no longer (?:accepting|available)|position (?:has been|is) filled|posting (?:has )?expired", body, re.I):
        return None
    if not any(
        re.fullmatch(r"apply(?: now| here| for this (?:job|role|position))?", el.get_text(" ", strip=True), re.I)
        for el in soup.select("a[href], button:not([disabled])")
    ):
        return None
    employer = soup.select_one('[itemprop="hiringOrganization"], meta[property="og:site_name"]')
    place = soup.select_one('[itemprop="jobLocation"]')
    return make_listing(
        url,
        headings[0].get_text(" ", strip=True),
        (employer.get("content") or employer.get_text(" ", strip=True)) if employer else None,
        roles,
        location,
        place.get_text(" ", strip=True) if place else "",
        body,
    )


def greenhouse_board(url: str) -> str | None:
    """Resolve a Greenhouse URL to a direct job API endpoint when a job ID is present,
    or to the board jobs endpoint otherwise."""
    parts = urlsplit(url)
    if parts.hostname in {"boards.greenhouse.io", "job-boards.greenhouse.io"}:
        segs = [s for s in parts.path.strip("/").split("/") if s]
        if not segs:
            return None
        token = segs[0]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", token) or token == "embed":
            return None
        if len(segs) >= 3 and segs[1] == "jobs" and segs[2].isdigit():
            return f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs/{segs[2]}"
        return f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs"
    return None


def lever_api_url(url: str) -> str | None:
    """Resolve a Lever job or board URL to its public JSON API endpoint."""
    parts = urlsplit(url)
    if parts.hostname not in {"jobs.lever.co", "jobs.eu.lever.co"}:
        return None
    api_host = "api.eu.lever.co" if parts.hostname == "jobs.eu.lever.co" else "api.lever.co"
    segs = [s for s in parts.path.strip("/").split("/") if s]
    if not segs or not re.fullmatch(r"[a-zA-Z0-9._-]{1,100}", segs[0]):
        return None
    company = segs[0]
    if len(segs) >= 2 and re.fullmatch(r"[a-f0-9-]{32,36}", segs[1], re.I):
        return f"https://{api_host}/v0/postings/{company}/{segs[1]}?mode=json"
    return f"https://{api_host}/v0/postings/{company}?mode=json"


def ashby_api_url(url: str) -> str | None:
    """Resolve an Ashby job or board URL to its public posting API endpoint."""
    parts = urlsplit(url)
    if parts.hostname != "jobs.ashbyhq.com":
        return None
    segs = [s for s in parts.path.strip("/").split("/") if s]
    if not segs or not re.fullmatch(r"[a-zA-Z0-9._-]{1,100}", segs[0]):
        return None
    return f"https://api.ashbyhq.com/posting-api/job-board/{segs[0]}"


def ats_api_url(url: str) -> str | None:
    """Map any supported ATS URL (Greenhouse, Lever, Ashby) to its JSON API endpoint."""
    return greenhouse_board(url) or lever_api_url(url) or ashby_api_url(url)


def _parse_greenhouse_payload(source: str, body: str, roles, location, details: dict, record) -> None:
    try:
        payload = json.loads(body)
    except ValueError:
        return
    if not isinstance(payload, dict):
        return

    # Single job detail response (direct job ID fetch)
    if isinstance(payload.get("id"), int) and "jobs" not in payload:
        place = location_names(payload.get("location"))
        description = BeautifulSoup(unescape(str(payload.get("content", ""))), "html.parser").get_text(" ")
        record(make_listing(
            payload.get("absolute_url") or "",
            payload.get("title"),
            payload.get("company_name"),
            roles,
            location,
            place,
            description,
        ))
        return

    # Board listing response
    for job in payload.get("jobs", []):
        if not isinstance(job, dict) or not isinstance(job.get("id"), int):
            continue
        title = job.get("title")
        if location_verdict(location, location_names(job.get("location"))) == "excluded":
            continue
        if isinstance(title, str) and (
            best_match(roles, title)
            or best_match(roles, re.sub(r"[,:( -]+retrieval\)?$", "", title, flags=re.I))
        ):
            details[f"{source}/{job['id']}"] = job["id"]


def _parse_lever_payload(source: str, body: str, roles, location, record) -> None:
    try:
        payload = json.loads(body)
    except ValueError:
        return
    items = payload if isinstance(payload, list) else ([payload] if isinstance(payload, dict) else [])
    parts = urlsplit(source)
    segs = [s for s in parts.path.strip("/").split("/") if s]
    fallback_company = segs[2] if len(segs) >= 3 else None

    for item in items:
        if not isinstance(item, dict):
            continue
        title = item.get("text") or item.get("title")
        if not isinstance(title, str):
            continue
        cats = item.get("categories") if isinstance(item.get("categories"), dict) else {}
        workplace = item.get("workplaceType") or ""
        place_parts = [workplace, cats.get("location") or "", ", ".join(cats.get("allLocations") or [])]
        evidence = " ".join(p for p in place_parts if p).strip()
        desc = item.get("descriptionPlain") or BeautifulSoup(str(item.get("description", "")), "html.parser").get_text(" ")
        url = item.get("hostedUrl") or item.get("applyUrl") or ""
        record(make_listing(url, title, fallback_company, roles, location, evidence, desc))


def _parse_ashby_payload(source: str, body: str, roles, location, record) -> None:
    try:
        payload = json.loads(body)
    except ValueError:
        return
    if not isinstance(payload, dict):
        return
    parts = urlsplit(source)
    segs = [s for s in parts.path.strip("/").split("/") if s]
    fallback_company = segs[-1] if segs else None

    for job in payload.get("jobs", []):
        if not isinstance(job, dict):
            continue
        title = job.get("title")
        if not isinstance(title, str):
            continue
        is_remote = job.get("isRemote")
        workplace = job.get("workplaceType") or ("Remote" if is_remote else "")
        loc_str = job.get("location") or ""
        evidence = " ".join(p for p in (workplace, loc_str) if p).strip()
        desc = job.get("descriptionPlain") or BeautifulSoup(str(job.get("descriptionHtml", "")), "html.parser").get_text(" ")
        url = job.get("jobUrl") or job.get("applyUrl") or ""
        record(make_listing(url, title, fallback_company, roles, location, evidence, desc))


def find_listings(
    roles,
    location,
    search,
    fetch,
    board_tokens=(),
    render=None,
    lever_tokens=(),
    ashby_tokens=(),
):
    roles = list(dict.fromkeys(r.strip() for r in roles if r.strip()))
    if not 1 <= len(roles) <= 4 or any(len(role) > 90 for role in roles) or len(location) > 100:
        return {"status": "Specify one to four concise job titles and an optional location.", "listings": []}

    # Bound discovery separately from page downloads.
    started_at = time.monotonic()
    deadline = started_at + 20
    now = datetime.now(timezone.utc)
    visited: set[str] = set()
    unique: dict[str, dict] = {}
    failed: set[str] = set()
    rendered: set[str] = set()

    def read(url):
        try:
            return fetch(url)
        except (ValueError, OSError, RuntimeError, httpx.HTTPError, httpx.InvalidURL):
            return url, ""

    def batch(pool, urls):
        candidates = [url for url in dict.fromkeys(urls) if url and url not in visited][: 24 - len(visited)]
        for offset in range(0, len(candidates), 8):
            if time.monotonic() >= deadline:
                break
            chunk = candidates[offset : offset + 8]
            visited.update(chunk)
            chunk_deadline = min(deadline, time.monotonic() + 2.5)
            futs = [pool.submit(read, u) for u in chunk]
            for url, fut in zip(chunk, futs):
                rem = chunk_deadline - time.monotonic()
                if rem <= 0:
                    if not fut.done():
                        fut.cancel()
                        yield url, (url, "")
                        continue
                    rem = 0.05
                try:
                    yield url, fut.result(timeout=rem)
                except Exception:
                    fut.cancel()
                    yield url, (url, "")

    def record(item):
        if item:
            unique[item["url"]] = item

    def _search_role(role: str, targeted: bool):
        base = " ".join(w for w in normalize(role).split() if w not in MODIFIERS)
        aliases = next((group for group in RELATED if base in map(normalize, group)), ())
        seen_terms: set[str] = set()
        ordered_terms: list[str] = []
        for candidate in (role, *aliases[:4]):
            key = normalize(candidate)
            if key and key not in seen_terms:
                seen_terms.add(key)
                ordered_terms.append(candidate)
        terms = " OR ".join(f'"{t}"' for t in ordered_terms)
        if targeted:
            scope = "(site:job-boards.greenhouse.io OR site:jobs.lever.co OR site:jobs.ashbyhq.com)"
        else:
            scope = f"job opening apply {EXCLUDED_AGGREGATOR_FILTER}"
        return role, search(f"({terms}) {location} {scope}", max_results=8, prefer_news=False)

    configured_board_urls = [
        f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs"
        for token in board_tokens[:4]
        if re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", token)
    ] + [
        f"https://api.lever.co/v0/postings/{token}?mode=json"
        for token in lever_tokens[:4]
        if re.fullmatch(r"[a-zA-Z0-9._-]{1,100}", token)
    ] + [
        f"https://api.ashbyhq.com/posting-api/job-board/{token}"
        for token in ashby_tokens[:4]
        if re.fullmatch(r"[a-zA-Z0-9._-]{1,100}", token)
    ]

    with ThreadPoolExecutor(max_workers=8) as pool:
        # Pass 1: ATS-first (targeted=True). Pass 2: General web fallback (targeted=False).
        for targeted in (True, False):
            if time.monotonic() >= deadline or len(visited) >= 24:
                break

            active_roles = []
            for role in roles:
                if not targeted:
                    confirmed_count = sum(
                        x["eligibility"] != "unconfirmed"
                        for x in unique.values()
                        if x["requested_role"] == role
                    )
                    if role in failed or confirmed_count >= 5:
                        continue
                active_roles.append(role)

            if not active_roles:
                continue

            # Prefetch configured ATS boards concurrently alongside web search in Pass 1
            prefetched_boards: list[tuple[str, tuple[str, str]]] = []
            board_futures = (
                [(u, pool.submit(read, u)) for u in dict.fromkeys(configured_board_urls) if u not in visited]
                if targeted
                else []
            )

            # Parallel search across active roles
            role_hits: list[tuple[str, list, list]] = []
            if len(active_roles) == 1:
                r_name, (hits, errors) = _search_role(active_roles[0], targeted)
                role_hits.append((r_name, hits, errors))
            else:
                futures = [pool.submit(_search_role, r, targeted) for r in active_roles]
                for fut in as_completed(futures):
                    try:
                        r_name, (hits, errors) = fut.result()
                        role_hits.append((r_name, hits, errors))
                    except Exception:
                        continue

            for b_url, fut in board_futures:
                visited.add(b_url)
                try:
                    prefetched_boards.append((b_url, fut.result()))
                except Exception:
                    continue

            urls: list[str] = []
            for r_name, hits, errors in role_hits:
                if errors and not hits:
                    failed.add(r_name)
                for hit in hits[:8]:
                    try:
                        url = canonical_url(hit.get("url") or "")
                        if url:
                            urls.append(ats_api_url(url) or url)
                    except ValueError:
                        continue

            def _all_roles_satisfied() -> bool:
                return all(
                    sum(x["eligibility"] == "confirmed" for x in unique.values() if x["requested_role"] == r) >= 5
                    for r in roles
                )

            details: dict[str, int] = {}
            fetched_sources = prefetched_boards + list(batch(pool, urls))
            for source, (final_url, body) in fetched_sources:
                if not body:
                    continue
                host = urlsplit(source).hostname or ""
                if host == "boards-api.greenhouse.io":
                    _parse_greenhouse_payload(source, body, roles, location, details, record)
                elif host in {"api.lever.co", "api.eu.lever.co"}:
                    _parse_lever_payload(source, body, roles, location, record)
                elif host == "api.ashbyhq.com":
                    _parse_ashby_payload(source, body, roles, location, record)
                else:
                    jobs = page_postings(BeautifulSoup(body, "html.parser"))
                    if jobs:
                        record(listing_from_records(final_url, jobs, roles, now, location))
                    elif (
                        render
                        and final_url not in rendered
                        and len(rendered) < 3
                        and time.monotonic() + 1 < deadline
                        and individual_posting_url(final_url)
                    ):
                        rendered.add(final_url)
                        rendered_url, html = render(final_url, deadline - time.monotonic())
                        if html:
                            record(rendered_listing(rendered_url, html, roles, now, location))
                if _all_roles_satisfied():
                    break

            # Fetch individual Greenhouse job details discovered from board listings
            detail_candidates = (
                list(details)[:8] if (unique and time.monotonic() - started_at >= 2.0) else details
            )
            for source, (_, body) in batch(pool, detail_candidates):
                if _all_roles_satisfied():
                    break
                try:
                    job = json.loads(body)
                    if not isinstance(job, dict) or job.get("id") != details[source]:
                        continue
                    place = location_names(job.get("location"))
                    description = BeautifulSoup(unescape(str(job.get("content", ""))), "html.parser").get_text(" ")
                    record(make_listing(
                        job.get("absolute_url") or "",
                        job.get("title"),
                        job.get("company_name"),
                        roles,
                        location,
                        place,
                        description,
                    ))
                except (TypeError, ValueError):
                    continue

            # If Pass 1 already yielded verified ATS results across all roles (or under live wall-time budget), skip Pass 2
            if targeted and (
                all(
                    sum(x["eligibility"] != "unconfirmed" for x in unique.values() if x["requested_role"] == r) >= 5
                    for r in roles
                )
                or (
                    time.monotonic() - started_at >= 1.5
                    and any(x["eligibility"] != "unconfirmed" for x in unique.values())
                )
            ):
                break

    listings = sorted(unique.values(), key=lambda x: (x["eligibility"] == "unconfirmed", x["match"] != "exact"))
    status = "Matches found" if listings else "No matching postings could be verified"
    if failed:
        status += ". Search was unavailable for one or more roles"
    shortlist = []
    for role in roles:
        shortlist.extend([item for item in listings if item["requested_role"] == role][:5])
    return {"status": status, "listings": shortlist}
