"""Verify individual job vacancies and evaluate role, seniority, and location eligibility."""
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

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

    # Do not match management/sales/recruiting roles when engineer/developer was requested
    disqualifiers = {
        "manager", "director", "vp", "sales", "recruiter", "recruiting",
        "talent", "marketing", "designer", "analyst", "people",
    }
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
        expiry_text = str(expiry).strip()
        if len(expiry_text) == 10:
            return date.fromisoformat(expiry_text) >= now.date()
        dt = datetime.fromisoformat(expiry_text.replace("Z", "+00:00"))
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


_CLOSED_TEXT_RE = re.compile(
    r"no longer (?:accepting|available)|position (?:has been|is) filled|"
    r"(?:job|posting|vacancy|role|requisition)\s+(?:has\s+)?(?:expired|closed|been filled|is no longer open)|"
    r"applications?\s+(?:are\s+)?closed",
    re.I,
)
_APPLY_CONTROL_RE = re.compile(
    r"apply(?: now| here| for this (?:job|role|position))?|submit application",
    re.I,
)
_GENERIC_INDEX_LAST_SEG = {
    "search", "all", "list", "openings", "careers", "jobs", "positions",
    "postings", "vacancies", "talent-community", "talent_community", "talent", "join-us",
}
_REQ_ID_RE = re.compile(r"\b(?:REQ|JOB|JR)[-_][A-Z0-9-]{2,}\b|\brequisition\s*(?:id|number|#)?\s*[:#]?\s*([A-Z0-9-]{3,})", re.I)

_COUNTRY_GROUP = (
    r"us|usa|u\.s\.|u\.s\.a\.|united states(?: of america)?|uk|u\.k\.|united kingdom|"
    r"britain|great britain|england|india|canada|europe|eu|emea|australia|germany|singapore"
)
_DESC_RESTRICTION_PATTERNS = (
    re.compile(
        r"(?:applicants?|candidates?|employees?|you|position|role)\s+(?:must|need to|should|are required to)\s+"
        r"(?:be\s+)?(?:reside|live|be\s+located|be\s+based)\s+in\s+(?:the\s+)?([^.;!\n]+)",
        re.I,
    ),
    re.compile(
        r"(?:must|required to)\s+(?:be\s+)?(?:reside|live|be\s+located|be\s+based)\s+in\s+(?:the\s+)?([^.;!\n]+)",
        re.I,
    ),
    re.compile(
        rf"\b({_COUNTRY_GROUP})\b[ -]+(?:residents?|citizens?|applicants?|candidates?)?[ -]*only\b",
        re.I,
    ),
    re.compile(
        r"(?:open|limited|restricted)\s+(?:only\s+)?to\s+(?:applicants?|candidates?|residents?)\s+"
        r"(?:in|of|from|residing in|located in|based in)\s+(?:the\s+)?([^.;!\n]+)",
        re.I,
    ),
    re.compile(
        r"(?:legally\s+)?(?:authorized|eligible)\s+to\s+work\s+in\s+(?:the\s+)?([^.;!\n]+)",
        re.I,
    ),
)
_DESC_EXCLUSION_RE = re.compile(
    r"\b(?:except|excluding|not available in|cannot hire in|unable to hire in|not open to)\s+([^.;!\n]+)",
    re.I,
)
_DESC_POSITIVE_PATTERNS = (
    re.compile(r"(?:we\s+)?(?:hire|hiring|open|available)\s+(?:remotely\s+)?(?:across|in|within|throughout|from)\s+([^.;!\n]+)", re.I),
    re.compile(r"\bremote(?:ly)?\s+(?:across|in|from|within|throughout)\s+([^.;!\n]+)", re.I),
    re.compile(r"(?:applicants?|candidates?)\s+(?:in|from)\s+([^.;!\n]+?)\s+(?:are\s+(?:welcome|eligible)|(?:may|can)\s+apply)", re.I),
)
_DESC_NON_REMOTE_RE = re.compile(
    r"(?:this\s+(?:role|position)\s+is\s+(?:an?\s+)?|must\s+work\s+)(?:on[ -]?site|in[ -]?office|hybrid)\b",
    re.I,
)


def _extract_description_location(description: str) -> dict:
    """Extract applicant location restrictions, exclusions, and positive remote eligibility from prose."""
    info = {
        "excluded": set(),
        "excluded_excerpt": "",
        "restricted": set(),
        "restricted_excerpt": "",
        "allowed": set(),
        "allowed_excerpt": "",
        "remote_confirmed": False,
        "non_remote": False,
        "non_remote_excerpt": "",
    }
    if not description:
        return info

    for raw_sentence in re.split(r"[.\n;!?]+", description):
        sentence = " ".join(raw_sentence.split())
        if not sentence:
            continue
        if _DESC_NON_REMOTE_RE.search(sentence) and not re.search(r"\b(?:not|no)\s+(?:on[ -]?site|hybrid)\b", sentence, re.I):
            info["non_remote"] = True
            info["non_remote_excerpt"] = info["non_remote_excerpt"] or sentence
        for exc_match in _DESC_EXCLUSION_RE.finditer(sentence):
            geos = _extract_geo_tokens(exc_match.group(1))
            if geos:
                info["excluded"].update(geos)
                info["excluded_excerpt"] = info["excluded_excerpt"] or sentence
        for pat in _DESC_RESTRICTION_PATTERNS:
            res_match = pat.search(sentence)
            if res_match:
                geos = _extract_geo_tokens(res_match.group(1))
                if geos:
                    info["restricted"].update(geos)
                    info["restricted_excerpt"] = info["restricted_excerpt"] or sentence
        for pat in _DESC_POSITIVE_PATTERNS:
            pos_match = pat.search(sentence)
            if pos_match:
                geos = _extract_geo_tokens(pos_match.group(1))
                if geos:
                    info["allowed"].update(geos)
                    info["allowed_excerpt"] = info["allowed_excerpt"] or sentence
                if re.search(r"\bremote(?:ly)?\b", sentence, re.I):
                    info["remote_confirmed"] = True
    return info


def assess_location(request: str, evidence: str, description: str = "") -> tuple[str, str]:
    """Return (verdict, qualifying_excerpt) using structured evidence and applicant prose constraints."""
    if not request or not request.strip():
        return "not requested", ""

    req_words = set(re.findall(r"\w+", request.casefold()))
    ev_text = (evidence or "").strip()
    ev_words = set(re.findall(r"\w+", ev_text.casefold()))
    remote = "remote" in req_words
    geography = _extract_geo_tokens(request)
    ev_geo = _extract_geo_tokens(ev_text)
    desc_info = _extract_description_location(description)

    if remote and (
        re.search(r"\b(on[ -]?site|hybrid|not remote)\b", ev_text, re.I) or desc_info["non_remote"]
    ):
        return "excluded", desc_info["non_remote_excerpt"] or ev_text

    # Explicit country/region restriction in structured header ("US only", "United States only", etc.)
    restricted = re.search(
        rf"\b({_COUNTRY_GROUP})[ -]+only\b",
        ev_text,
        re.I,
    )
    if restricted and geography:
        restricted_geo = _extract_geo_tokens(restricted.group(1))
        if restricted_geo and not geography.intersection(restricted_geo):
            return "excluded", restricted.group(0)

    # Explicit exclusions ("except California", "excluding India", etc.) in header or prose
    if geography:
        for exc_match in re.finditer(r"\b(?:except|excluding)\s+([a-zA-Z0-9 ,.&/-]{2,60})", ev_text, re.I):
            excluded_geo = _extract_geo_tokens(exc_match.group(1))
            if geography.intersection(excluded_geo):
                return "excluded", exc_match.group(0)
        if geography.intersection(desc_info["excluded"]):
            return "excluded", desc_info["excluded_excerpt"]

    # Explicit residency / work-location restriction in prose overrides broad "Remote Worldwide" headers
    if geography and desc_info["restricted"] and not geography.intersection(desc_info["restricted"]):
        return "excluded", desc_info["restricted_excerpt"]

    broad_remote = bool(ev_words.intersection({"worldwide", "globally", "anywhere"}))
    has_remote = ("remote" in ev_words) or desc_info["remote_confirmed"] or broad_remote
    if remote and not has_remote:
        return "unconfirmed", ""

    if not geography:
        if not remote or ("remote" in ev_words) or desc_info["remote_confirmed"]:
            return "confirmed", desc_info["allowed_excerpt"] or ev_text
        return "unconfirmed", ""

    if geography <= desc_info["allowed"] and (not remote or has_remote):
        return "confirmed", desc_info["allowed_excerpt"] or ev_text

    if geography <= ev_geo or (remote and broad_remote):
        return "confirmed", desc_info["allowed_excerpt"] or ev_text

    if geography.intersection(desc_info["restricted"]) and (not remote or has_remote):
        return "confirmed", desc_info["restricted_excerpt"] or ev_text

    return "unconfirmed", ""


def location_verdict(request: str, evidence: str, description: str = "") -> str:
    return assess_location(request, evidence, description)[0]


def make_listing(url, title, employer, roles, location, evidence, description="", verified_at=None):
    match = best_match(roles, title, description)
    verdict, excerpt = assess_location(location, evidence, description)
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
        "evidence": excerpt or (evidence or ""),
        "verified_at": verified_at or datetime.now(timezone.utc).isoformat(),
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


def _is_generic_careers_destination(url: str) -> bool:
    if not url:
        return True
    path = urlsplit(url).path.rstrip("/")
    if not path:
        return True
    return path.rsplit("/", 1)[-1].lower() in _GENERIC_INDEX_LAST_SEG


def _extract_req_ids(text: str) -> set[str]:
    ids: set[str] = set()
    for match in _REQ_ID_RE.finditer(text or ""):
        token = (match.group(1) or match.group(0)).strip().upper()
        if token:
            ids.add(token)
    return ids


def _strip_chrome(soup: BeautifulSoup) -> BeautifulSoup:
    for elem in soup(["script", "style", "nav", "footer"]):
        elem.decompose()
    return soup


def _extract_apply_links(soup: BeautifulSoup, base_url: str) -> list[str]:
    links: list[str] = []
    for el in soup.select("a[href]"):
        label = el.get_text(" ", strip=True) or el.get("aria-label") or el.get("title") or ""
        if _APPLY_CONTROL_RE.fullmatch(label) or re.search(r"\bapply\b", label, re.I):
            resolved = canonical_url(urljoin(base_url, str(el["href"])))
            if resolved and resolved not in links:
                links.append(resolved)
    return links


def _has_embedded_apply_form(soup: BeautifulSoup) -> bool:
    for form in soup.find_all("form"):
        if form.select("input:not([type='hidden']), textarea, select") and form.select("button, input[type='submit']"):
            return True
    return False


def _posting_slug(url: str) -> str | None:
    path = urlsplit(url).path.rstrip("/")
    match = re.search(r"/(?:jobs?|careers?|positions?|postings?|vacancies)/([^/]+)$", path, re.I)
    return match.group(1).lower() if match else None


def _verify_apply_destination(detail_url: str, detail_title: str, detail_text: str, soup: BeautifulSoup, fetch=None) -> bool:
    apply_links = _extract_apply_links(soup, detail_url)
    if not apply_links:
        has_apply_btn = any(
            _APPLY_CONTROL_RE.fullmatch(el.get_text(" ", strip=True))
            for el in soup.select("button:not([disabled])")
        )
        return has_apply_btn or _has_embedded_apply_form(soup)

    detail_slug = _posting_slug(detail_url)
    detail_reqs = _extract_req_ids(detail_text)

    for target_url in apply_links:
        if _is_generic_careers_destination(target_url):
            continue
        target_slug = _posting_slug(target_url)
        if detail_slug and target_slug and target_slug != detail_slug and "/apply" not in urlsplit(target_url).path.lower():
            if fetch is None:
                continue

        if fetch is None:
            return True

        dest_final_url, dest_html = fetch(target_url)
        if not dest_html:
            continue
        if _is_generic_careers_destination(dest_final_url or target_url):
            continue

        dest_soup = _strip_chrome(BeautifulSoup(dest_html, "html.parser"))
        dest_text = dest_soup.get_text(" ", strip=True)
        if _CLOSED_TEXT_RE.search(dest_text):
            continue

        dest_reqs = _extract_req_ids(dest_text)
        if detail_reqs and dest_reqs and not detail_reqs.intersection(dest_reqs):
            continue

        dest_h1 = dest_soup.find("h1")
        if dest_h1:
            raw_h1 = dest_h1.get_text(" ", strip=True)
            cleaned_h1 = re.sub(r"^apply(?:\s+now)?(?:\s+(?:for|to))?[:\s-]+", "", raw_h1, flags=re.I).strip()
            title_matches = (
                detail_title.casefold() in raw_h1.casefold()
                or cleaned_h1.casefold() in detail_title.casefold()
                or best_match([detail_title], cleaned_h1) is not None
            )
            if not title_matches and not (detail_reqs and detail_reqs.intersection(dest_reqs)):
                continue

        return True

    return False


def listing_from_records(url, jobs, roles, now, location, html="", fetch=None):
    if len(jobs) != 1 or not individual_posting_url(url):
        return None
    job = jobs[0]
    title = job.get("title")
    if not isinstance(title, str) or not still_open(job.get("validThrough"), now):
        return None
    if html:
        soup = _strip_chrome(BeautifulSoup(html, "html.parser"))
        visible_text = soup.get_text(" ", strip=True)
        if _CLOSED_TEXT_RE.search(visible_text):
            return None
        if _extract_apply_links(soup, url) and not _verify_apply_destination(url, title, visible_text, soup, fetch=fetch):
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
        verified_at=now.isoformat(),
    )


def individual_posting_url(url):
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    if not path or path.rsplit("/", 1)[-1].lower() in _GENERIC_INDEX_LAST_SEG:
        return False
    if parts.hostname in {"jobs.lever.co", "jobs.eu.lever.co", "jobs.ashbyhq.com"}:
        return bool(re.fullmatch(r"/[^/]+/[a-f0-9-]{32,36}", path, re.I))
    return bool(re.search(r"/(?:jobs?|careers?|positions?|postings?|vacancies)/[^/]+", path, re.I))


def rendered_listing(url, html, roles, now, location, fetch=None):
    if not individual_posting_url(url):
        return None
    soup = BeautifulSoup(html, "html.parser")
    jobs = page_postings(soup)
    if jobs:
        return listing_from_records(url, jobs, roles, now, location, html=html, fetch=fetch)
    _strip_chrome(soup)
    headings = soup.find_all("h1")
    if len(headings) != 1:
        return None
    body = soup.get_text(" ", strip=True)
    if _CLOSED_TEXT_RE.search(body):
        return None
    title = headings[0].get_text(" ", strip=True)
    if not _verify_apply_destination(url, title, body, soup, fetch=fetch):
        return None
    employer = soup.select_one('[itemprop="hiringOrganization"], meta[property="og:site_name"]')
    place = soup.select_one('[itemprop="jobLocation"]')
    return make_listing(
        url,
        title,
        (employer.get("content") or employer.get_text(" ", strip=True)) if employer else None,
        roles,
        location,
        place.get_text(" ", strip=True) if place else "",
        body,
        verified_at=now.isoformat(),
    )


# ---------------------------------------------------------------------------
# Commit 1: Separated Observation & Eligibility Verifier + Shortlist Builder
# ---------------------------------------------------------------------------

_RAG_DUTIES_RE = re.compile(
    r"\b(?:rag|retrieval(?:[ -]augmented)?|embeddings?|indexing|vector\s*(?:db|database|search|store)|rerank(?:ing|er)?|evaluation)\b",
    re.I,
)
_SENIOR_SIGNALS_RE = re.compile(
    r"\b(?:senior|sr\.?|staff|principal|lead|manager|director|architect|5\+\s*years?|6\+\s*years?|7\+\s*years?|8\+\s*years?|10\+\s*years?|at\s+least\s+[5-9]\s+years?)\b",
    re.I,
)
_JUNIOR_SIGNALS_RE = re.compile(
    r"\b(?:junior|jr\.?|entry[- ]level|new\s+grad|graduate|associate|early[- ]career|0[-–]2\s*years?|0[-–]3\s*years?|1[-–]2\s*years?|1[-–]3\s*years?)\b",
    re.I,
)
_INTERN_SIGNALS_RE = re.compile(r"\b(?:intern|internship|co[- ]op)\b", re.I)
_WORK_MODE_VALUES = {"remote", "hybrid", "onsite"}


def evaluate_expiry(
    expiry: str | None,
    now: datetime,
    source_timezone: str | None = None,
) -> str:
    """Classify an expiry string as 'open', 'closed', 'ambiguous', or 'missing'."""
    if expiry is None or not str(expiry).strip():
        return "missing"
    raw = str(expiry).strip()
    try:
        if len(raw) == 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            exp_date = date.fromisoformat(raw)
            if source_timezone:
                try:
                    tz = ZoneInfo(source_timezone)
                    local_today = now.astimezone(tz).date()
                    return "open" if exp_date >= local_today else "closed"
                except ZoneInfoNotFoundError:
                    pass
            utc_today = now.astimezone(timezone.utc).date()
            if exp_date < utc_today - timedelta(days=1):
                return "closed"
            if exp_date > utc_today + timedelta(days=1):
                return "open"
            return "ambiguous"

        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            if not source_timezone:
                return "ambiguous"
            try:
                dt = dt.replace(tzinfo=ZoneInfo(source_timezone))
            except ZoneInfoNotFoundError:
                return "ambiguous"
        return "open" if dt.astimezone(timezone.utc) >= now.astimezone(timezone.utc) else "closed"
    except (ValueError, TypeError):
        return "ambiguous"


@dataclass(frozen=True)
class StructuredJobQuery:
    roles: tuple[str, ...]
    seniority: tuple[str, ...] = ()
    work_mode: str = ""
    applicant_country: str = ""
    location_raw: str = ""


def _normalize_seniority_tokens(items: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    out: list[str] = []
    for raw in items or ():
        for tok in normalize(str(raw)).split():
            if tok in {"intern", "junior", "senior", "staff", "principal", "lead", "associate"} and tok not in out:
                out.append(tok)
    return tuple(out)


def parse_structured_query(
    roles: list[str] | tuple[str, ...],
    location: str = "",
    seniority: list[str] | tuple[str, ...] | None = None,
    work_mode: str = "",
) -> StructuredJobQuery:
    cleaned_roles = tuple(dict.fromkeys(r.strip() for r in roles if r and r.strip()))
    loc_text = (location or "").strip()
    inferred_mode = (work_mode or "").strip().lower()
    if inferred_mode == "on-site":
        inferred_mode = "onsite"
    if not inferred_mode and loc_text:
        if re.search(r"\bremote\b", loc_text, re.I):
            inferred_mode = "remote"
        elif re.search(r"\bhybrid\b", loc_text, re.I):
            inferred_mode = "hybrid"
        elif re.search(r"\bon[ -]?site\b", loc_text, re.I):
            inferred_mode = "onsite"

    explicit_seniority = _normalize_seniority_tokens(seniority)
    if not explicit_seniority:
        role_seniority: list[str] = []
        for role in cleaned_roles:
            for tok in normalize(role).split():
                if tok in {"intern", "junior", "senior", "staff", "principal", "lead", "associate"} and tok not in role_seniority:
                    role_seniority.append(tok)
        explicit_seniority = tuple(role_seniority)

    country_tokens = sorted(_extract_geo_tokens(loc_text))
    return StructuredJobQuery(
        roles=cleaned_roles,
        seniority=explicit_seniority,
        work_mode=inferred_mode if inferred_mode in _WORK_MODE_VALUES else "",
        applicant_country=", ".join(country_tokens),
        location_raw=loc_text or (" ".join(filter(None, [inferred_mode]))),
    )


@dataclass
class VacancyObservation:
    source_id: str
    original_url: str
    final_detail_url: str
    employer: str | None = None
    title: str | None = None
    requisition_id: str | None = None
    canonical_url_value: str = ""
    http_status: int | None = None
    retrieved_at: str = ""
    source_timezone: str | None = None
    closed_message: str | None = None
    raw_expiry: str | None = None
    parsed_expiry: str | None = None
    date_posted: str | None = None
    apply_destination: str | None = None
    apply_final_url: str | None = None
    apply_form_embedded: bool = False
    apply_identity_evidence: str | None = None
    apply_status: str = "unchecked"
    apply_error: str | None = None
    login_walled: bool = False
    retry_after: str | None = None
    error_category: str | None = None
    responsibilities: str = ""
    experience_requirements: str = ""
    employment_type: str = ""
    work_mode_text: str = ""
    allowed_locations: str = ""
    explicit_exclusions: str = ""
    supporting_excerpts: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.canonical_url_value:
            self.canonical_url_value = canonical_url(self.final_detail_url or self.original_url)
        if not self.retrieved_at:
            self.retrieved_at = datetime.now(timezone.utc).isoformat()
        if self.raw_expiry and not self.parsed_expiry:
            self.parsed_expiry = str(self.raw_expiry).strip()


@dataclass
class VacancyVerdict:
    job_id: str
    vacancy_status: str  # open | closed | unknown
    role_verdict: str  # match | mismatch | unknown | not_requested
    seniority_verdict: str  # match | mismatch | unknown | not_requested
    location_verdict: str  # match | mismatch | unknown | not_requested
    requested_role: str | None = None
    match_rank: str | None = None
    reason_codes: list[str] = field(default_factory=list)
    evidence: dict[str, str] = field(default_factory=dict)
    last_successful_verification: str | None = None
    last_attempt: str = ""
    error_category: str | None = None
    publishable: bool = False


def stable_job_id(obs: VacancyObservation) -> str:
    key = (
        f"{obs.source_id}::req::{obs.requisition_id.strip().upper()}"
        if obs.requisition_id and obs.requisition_id.strip()
        else f"{obs.source_id}::url::{obs.canonical_url_value or obs.final_detail_url}"
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _assess_vacancy_status(obs: VacancyObservation, now: datetime) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if obs.http_status in {404, 410}:
        return "closed", [f"http_{obs.http_status}"]
    final_url = obs.final_detail_url or obs.original_url
    if not final_url or _is_generic_careers_destination(final_url) or not individual_posting_url(final_url):
        return "closed", ["detail_redirected_or_index"]

    if obs.error_category in {"timeout", "network_error", "browser_crash", "rate_limited"}:
        return "unknown", [obs.error_category]
    if obs.http_status in {403, 429} or (obs.http_status is not None and obs.http_status >= 500):
        return "unknown", [f"http_{obs.http_status}"]
    if obs.login_walled:
        return "unknown", ["login_walled"]

    expiry_state = evaluate_expiry(obs.raw_expiry, now, source_timezone=obs.source_timezone)
    if expiry_state == "closed":
        return "closed", ["expired"]
    if obs.closed_message and obs.closed_message.strip():
        return "closed", ["explicit_closure"]
    if _CLOSED_TEXT_RE.search(f"{obs.responsibilities} {obs.work_mode_text}"):
        return "closed", ["explicit_closure"]
    if expiry_state == "ambiguous":
        return "unknown", ["ambiguous_expiry"]

    if obs.apply_status == "closed":
        return "closed", ["apply_closed"]
    if obs.apply_status in {"mismatch", "generic_index"}:
        return "closed", [f"apply_{obs.apply_status}"]
    if obs.apply_status in {"unavailable", "login_walled", "unchecked"}:
        return "unknown", [f"apply_{obs.apply_status}"]
    if obs.apply_status == "open" and (obs.apply_identity_evidence or obs.apply_form_embedded):
        reasons.append("apply_verified")
        return "open", reasons

    return "unknown", ["missing_apply_identity"]


def _assess_role_verdict(obs: VacancyObservation, query: StructuredJobQuery) -> tuple[str, str | None, str | None, str]:
    title = (obs.title or "").strip()
    if not query.roles:
        return "not_requested", None, None, ""
    if not title:
        return "unknown", None, None, ""

    # Strip requested seniority tokens when comparing base role against title so seniority is evaluated independently.
    role_candidates = []
    for r in query.roles:
        stripped = " ".join(w for w in normalize(r).split() if w not in SENIORITY_MODIFIERS)
        role_candidates.append((r, stripped or r))

    best: tuple[int, str, str] | None = None
    for orig_role, base_role in role_candidates:
        rank = match_rank(base_role, title)
        if rank is None:
            continue
        if best is None or rank < best[0]:
            best = (rank, orig_role, base_role)

    if best is None:
        return "mismatch", None, None, f"title:{title}"

    rank, matched_role, base_role = best
    title_base = " ".join(w for w in normalize(title).split() if w not in MODIFIERS)
    req_base = normalize(base_role)

    # Related RAG title check: require core duties evidence when title doesn't mention RAG/retrieval directly.
    if rank == 1 and "rag" in req_base.split() and "rag" not in title_base.split() and "retrieval" not in title_base.split():
        duties = (obs.responsibilities or "").strip()
        if not duties or not _RAG_DUTIES_RE.search(duties):
            return "mismatch", None, None, f"insufficient_rag_duties:{title}"
        rag_match = _RAG_DUTIES_RE.search(duties)
        return "match", matched_role, "related", f"responsibilities:{rag_match.group(0)}"

    return "match", matched_role, ("related" if rank else "exact"), f"title:{title}"


def _assess_seniority_verdict(obs: VacancyObservation, query: StructuredJobQuery) -> tuple[str, str]:
    if not query.seniority:
        return "not_requested", ""

    wanted = set(query.seniority)
    title_text = obs.title or ""
    req_text = " ".join(filter(None, [obs.experience_requirements, obs.employment_type]))
    combined = " ".join(filter(None, [title_text, req_text]))

    cand_is_intern = bool(_INTERN_SIGNALS_RE.search(combined))
    cand_is_junior = bool(_JUNIOR_SIGNALS_RE.search(combined))
    cand_is_senior = bool(_SENIOR_SIGNALS_RE.search(combined))

    strict_entry = wanted <= {"intern", "junior", "associate"}
    if strict_entry and cand_is_senior:
        m = _SENIOR_SIGNALS_RE.search(combined)
        return "mismatch", f"seniority:{m.group(0)}"

    if "intern" in wanted and cand_is_intern:
        m = _INTERN_SIGNALS_RE.search(combined)
        return "match", f"seniority:{m.group(0)}"
    if wanted.intersection({"junior", "associate"}) and cand_is_junior:
        m = _JUNIOR_SIGNALS_RE.search(combined)
        return "match", f"seniority:{m.group(0)}"
    if wanted.intersection({"senior", "staff", "principal", "lead"}) and cand_is_senior:
        m = _SENIOR_SIGNALS_RE.search(combined)
        return "match", f"seniority:{m.group(0)}"

    if strict_entry:
        return "unknown", "seniority_missing"
    return "unknown", "seniority_missing"


def _assess_location_constraint(obs: VacancyObservation, query: StructuredJobQuery) -> tuple[str, str]:
    req_parts = [query.work_mode, query.applicant_country]
    request_str = " ".join(p for p in req_parts if p).strip() or query.location_raw
    if not request_str:
        return "not_requested", ""

    structured_ev = " ".join(filter(None, [obs.work_mode_text, obs.allowed_locations])).strip()
    prose = " ".join(filter(None, [obs.explicit_exclusions, obs.responsibilities])).strip()
    verdict, excerpt = assess_location(request_str, structured_ev, prose)

    # Enforce explicit hybrid/onsite mismatch against strict remote query even if country matches
    if query.work_mode == "remote" and re.search(r"\b(hybrid|on[ -]?site|in[- ]office)\b", structured_ev, re.I):
        return "mismatch", structured_ev

    mapping = {
        "confirmed": "match",
        "excluded": "mismatch",
        "unconfirmed": "unknown",
        "not requested": "not_requested",
    }
    return mapping[verdict], excerpt


def verify_vacancy_observation(
    obs: VacancyObservation,
    query: StructuredJobQuery,
    *,
    now: datetime | None = None,
) -> VacancyVerdict:
    """Evaluate a VacancyObservation against a StructuredJobQuery without performing network I/O."""
    now_dt = now or datetime.now(timezone.utc)
    job_id = stable_job_id(obs)
    reasons: list[str] = []
    evidence: dict[str, str] = {}

    vacancy_status, status_reasons = _assess_vacancy_status(obs, now_dt)
    reasons.extend(status_reasons)

    role_v, matched_role, match_rank_label, role_ev = _assess_role_verdict(obs, query)
    if role_ev:
        evidence["role"] = role_ev
    if role_v != "match" and role_v != "not_requested":
        reasons.append(f"role_{role_v}")

    seniority_v, seniority_ev = _assess_seniority_verdict(obs, query)
    if seniority_ev:
        evidence["seniority"] = seniority_ev
    if seniority_v not in {"match", "not_requested"}:
        reasons.append(f"seniority_{seniority_v}")

    location_v, location_ev = _assess_location_constraint(obs, query)
    if location_ev:
        evidence["location"] = location_ev
    if location_v not in {"match", "not_requested"}:
        reasons.append(f"location_{location_v}")

    if obs.apply_identity_evidence:
        evidence["apply"] = obs.apply_identity_evidence

    final_canon = canonical_url(obs.final_detail_url)
    publishable = (
        vacancy_status == "open"
        and role_v in {"match", "not_requested"}
        and seniority_v in {"match", "not_requested"}
        and location_v in {"match", "not_requested"}
        and bool(final_canon)
    )
    last_ok = obs.retrieved_at if vacancy_status != "unknown" else None

    return VacancyVerdict(
        job_id=job_id,
        vacancy_status=vacancy_status,
        role_verdict=role_v,
        seniority_verdict=seniority_v,
        location_verdict=location_v,
        requested_role=matched_role,
        match_rank=match_rank_label,
        reason_codes=reasons,
        evidence=evidence,
        last_successful_verification=last_ok,
        last_attempt=obs.retrieved_at,
        error_category=obs.error_category,
        publishable=publishable,
    )


def _dedup_key(obs: VacancyObservation) -> str:
    if obs.requisition_id and obs.requisition_id.strip():
        return f"{obs.source_id}::req::{obs.requisition_id.strip().upper()}"
    return f"url::{obs.canonical_url_value or canonical_url(obs.final_detail_url or obs.original_url)}"


def build_verified_shortlist(
    observations: list[VacancyObservation],
    query: StructuredJobQuery,
    *,
    now: datetime | None = None,
    freshness_seconds: int = 900,
    per_role_limit: int = 5,
    failed_roles: set[str] | tuple[str, ...] = (),
) -> dict:
    """Verify, deduplicate (newest attempt wins), freshness-filter, and allocate per-role cards."""
    now_dt = now or datetime.now(timezone.utc)
    newest_by_key: dict[str, VacancyObservation] = {}
    for obs in observations:
        key = _dedup_key(obs)
        prev = newest_by_key.get(key)
        if prev is None or obs.retrieved_at >= prev.retrieved_at:
            newest_by_key[key] = obs

    verified_cards: list[dict] = []
    unknown_count = 0
    retry_candidates: list[str] = []

    for obs in newest_by_key.values():
        verdict = verify_vacancy_observation(obs, query, now=now_dt)
        if verdict.vacancy_status == "unknown":
            unknown_count += 1
            retry_candidates.append(obs.final_detail_url or obs.original_url)
            continue

        # Freshness policy check: expired positive verification cannot be published.
        if verdict.last_successful_verification:
            try:
                verified_dt = datetime.fromisoformat(verdict.last_successful_verification.replace("Z", "+00:00"))
                if (now_dt - verified_dt).total_seconds() > freshness_seconds:
                    unknown_count += 1
                    retry_candidates.append(obs.final_detail_url or obs.original_url)
                    continue
            except ValueError:
                continue

        if not verdict.publishable:
            continue

        verified_cards.append({
            "job_id": verdict.job_id,
            "url": canonical_url(obs.final_detail_url or obs.original_url),
            "title": obs.title,
            "employer": obs.employer,
            "requested_role": verdict.requested_role,
            "match": verdict.match_rank or "exact",
            "location": obs.allowed_locations or obs.work_mode_text or None,
            "eligibility": "confirmed",
            "verified_at": verdict.last_successful_verification,
            "evidence": verdict.evidence,
            "requisition_id": obs.requisition_id,
        })

    # Deterministic sort: exact before related, newest verification first, then stable job_id
    verified_cards.sort(
        key=lambda c: (c["match"] != "exact", c["verified_at"] or "", c["job_id"]),
    )
    # Sort descending on verified_at while keeping exact before related and stable job_id ascending
    verified_cards.sort(key=lambda c: c["job_id"])
    verified_cards.sort(key=lambda c: c["verified_at"] or "", reverse=True)
    verified_cards.sort(key=lambda c: c["match"] != "exact")

    shortlist: list[dict] = []
    role_summaries: list[dict] = []
    failed_set = set(failed_roles)

    for role in query.roles:
        role_matches = [c for c in verified_cards if c["requested_role"] == role][:per_role_limit]
        shortlist.extend(role_matches)
        if role_matches:
            outcome = "verified_matches"
        elif role in failed_set or (unknown_count > 0 and not newest_by_key):
            outcome = "sources_unavailable"
        else:
            outcome = "no_verified_matches"
        role_summaries.append({
            "role": role,
            "outcome": outcome,
            "verified_count": len(role_matches),
        })

    if failed_set or (unknown_count > 0 and not shortlist):
        overall_status = "sources_unavailable" if (len(failed_set) == len(query.roles) and not shortlist) else "partial"
    elif shortlist:
        overall_status = "ok"
    else:
        overall_status = "no_verified_matches"

    return {
        "status": overall_status,
        "listings": shortlist,
        "roles": role_summaries,
        "checked_candidates": len(newest_by_key),
        "unknown_count": unknown_count,
        "retry_candidates": retry_candidates,
    }


def extract_job_results_from_tool_content(raw_content: str) -> dict | None:
    """Decode a search_job_listings ToolMessage (compacted or raw) into structured job_results."""
    if not isinstance(raw_content, str) or not raw_content.strip():
        return None
    try:
        payload = json.loads(raw_content)
    except ValueError:
        return None
    if not isinstance(payload, dict) or "listings" not in payload:
        return None
    rows = payload.get("listings") or []
    cols = payload.get("columns")
    if isinstance(cols, list) and rows and isinstance(rows[0], list):
        listings = [dict(zip(cols, row)) for row in rows if isinstance(row, list)]
    else:
        listings = [r for r in rows if isinstance(r, dict)]
    out = {
        "status": payload.get("status", "ok"),
        "listings": listings,
    }
    for extra_key in ("roles", "checked_candidates", "unknown_count", "coverage_summary"):
        if extra_key in payload:
            out[extra_key] = payload[extra_key]
    return out
