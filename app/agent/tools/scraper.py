"""Browser-backed public page reader and content extraction utilities."""
from __future__ import annotations

import html
import ipaddress
import logging
import re
import socket
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

import httpx
from bs4 import BeautifulSoup
import trafilatura

from app.config import (
    BROWSER_VERIFY_TIMEOUT_SECONDS,
    SCRAPE_MAX_CHARS,
    SCRAPE_MIN_CONTENT_CHARS,
)

if TYPE_CHECKING:
    from app.agent.tools.browser_worker import BrowserWorker

logger = logging.getLogger(__name__)

MAX_RAW_HTML_BYTES = 2 * 1024 * 1024  # 2 MB cap before parsing

JS_CHALLENGE_MARKERS = (
    "enable javascript",
    "you need to enable javascript",
    "please enable cookies",
    "checking your browser",
    "just a moment...",
    "ddos protection by",
    "cf-browser-verification",
)

SPA_SHELL_RE = re.compile(
    r'<div[^>]+id=["\'](?:root|app|__next|__nuxt)["\'][^>]*>\s*</div>',
    re.I,
)
SEMANTIC_HTML_RE = re.compile(r"<(?:p|article|main|h1|h2|li|table)\b", re.I)

BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "169.254.169.254",
}

_WORKER_LOCK = threading.Lock()
_SHARED_WORKER: Optional["BrowserWorker"] = None


def get_browser_worker() -> "BrowserWorker":
    """Return the lazily initialized shared BrowserWorker."""
    global _SHARED_WORKER
    if _SHARED_WORKER is None:
        with _WORKER_LOCK:
            if _SHARED_WORKER is None:
                from app.agent.tools.browser_worker import BrowserWorker

                _SHARED_WORKER = BrowserWorker(allow_private_network=False)
    return _SHARED_WORKER


def set_browser_worker(worker: Optional["BrowserWorker"]) -> None:
    """Override or clear the shared BrowserWorker (primarily for tests)."""
    global _SHARED_WORKER
    with _WORKER_LOCK:
        _SHARED_WORKER = worker


def shutdown_browser_worker() -> None:
    """Shut down the shared BrowserWorker if it was initialized."""
    global _SHARED_WORKER
    with _WORKER_LOCK:
        worker = _SHARED_WORKER
        _SHARED_WORKER = None
    if worker is not None:
        worker.shutdown()


@dataclass
class ScrapeResult:
    """Structured result from reading a single URL via BrowserWorker."""

    url: str
    title: str = ""
    content: str = ""
    method: str = "none"  # browser_worker | error
    error: Optional[str] = None
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return bool(self.content.strip()) and self.error is None


def clean_html_text(raw_html: str) -> str:
    """Strip HTML tags and normalize whitespace (lightweight fallback)."""
    cleaned = re.sub(
        r"<(script|style)[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return html.unescape(cleaned)


def _is_disallowed_ip(ip_str: str) -> bool:
    """Return True if an IP address is private, loopback, link-local, or reserved."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if getattr(ip_obj, "ipv4_mapped", None):
        return _is_disallowed_ip(str(ip_obj.ipv4_mapped))
    return not ip_obj.is_global or ip_obj.is_multicast or ip_obj.is_reserved


class UnsafeDestination(ValueError):
    pass


def _destination(url):
    if not isinstance(url, str):
        raise UnsafeDestination("Invalid URL.")
    target = httpx.URL(url.strip())
    host = target.host.lower().rstrip(".")
    if (
        target.scheme not in {"http", "https"}
        or not host
        or target.userinfo
        or host in BLOCKED_HOSTNAMES
        or host.endswith((".internal", ".local", ".localhost"))
    ):
        raise UnsafeDestination("Only public HTTP(S) destinations are allowed.")
    port = target.port or (443 if target.scheme == "https" else 80)
    addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    if not addresses or any(_is_disallowed_ip(item[4][0]) for item in addresses):
        raise UnsafeDestination("Destination is outside the public network.")
    return target, addresses[0][4][0]


def validate_public_url(url: str) -> Tuple[bool, str]:
    try:
        _destination(url)
        return True, url.strip()
    except (ValueError, httpx.InvalidURL, OSError):
        return False, "Invalid or unavailable public destination."


def extract_clean_content(raw_html: str) -> Tuple[str, str]:
    """Extract (title, clean_markdown_text) from HTML using Trafilatura -> BS4 -> regex."""
    if not raw_html or not raw_html.strip():
        return "", ""

    bounded_html = raw_html[:MAX_RAW_HTML_BYTES]
    title = ""

    # 1. Try Trafilatura (best main-content & boilerplate removal)
    try:
        meta = trafilatura.extract_metadata(bounded_html)
        if meta and meta.title:
            title = meta.title.strip()

        extracted = trafilatura.extract(
            bounded_html,
            output_format="markdown",
            include_links=False,
            include_tables=True,
            favor_precision=False,
        )
        if extracted and extracted.strip():
            return title, extracted.strip()
    except Exception as exc:
        logger.debug("Trafilatura extraction failed, falling back to BS4: %s", exc)

    # 2. Fallback to BeautifulSoup DOM cleaning
    try:
        soup = BeautifulSoup(bounded_html, "lxml")
        if not title and soup.title and soup.title.string:
            title = soup.title.string.strip()

        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside"]):
            tag.decompose()

        lines: List[str] = []
        for elem in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote"]):
            text = re.sub(r"\s+", " ", elem.get_text(" ", strip=True))
            if not text:
                continue
            if elem.name in ("h1", "h2", "h3", "h4"):
                level = "#" * int(elem.name[1])
                lines.append(f"{level} {text}")
            elif elem.name == "li":
                lines.append(f"- {text}")
            else:
                lines.append(text)

        if lines:
            deduped: List[str] = []
            for line in lines:
                if not deduped or deduped[-1] != line:
                    deduped.append(line)
            return title, "\n\n".join(deduped).strip()

        body_text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
        if body_text:
            return title, body_text
    except Exception as exc:
        logger.debug("BeautifulSoup extraction failed, falling back to regex: %s", exc)

    # 3. Last-resort regex strip
    return title, clean_html_text(bounded_html)


def _needs_js_fallback(
    text: str,
    status_code: Optional[int] = None,
    raw_html: str = "",
) -> bool:
    """Detect whether extracted output is likely a JS-rendered shell or soft bot block."""
    if status_code in (401, 403, 429, 503):
        return True
    stripped = (text or "").strip()
    lower = stripped.lower()
    if any(marker in lower for marker in JS_CHALLENGE_MARKERS):
        return True
    if raw_html and SPA_SHELL_RE.search(raw_html) and len(stripped) < SCRAPE_MIN_CONTENT_CHARS:
        return True
    if len(stripped) < 80:
        return True
    if len(stripped) < SCRAPE_MIN_CONTENT_CHARS:
        if raw_html and SEMANTIC_HTML_RE.search(raw_html) and not SPA_SHELL_RE.search(raw_html):
            return False
        return True
    return False


def focus_and_truncate(
    content: str,
    focus_query: Optional[str] = None,
    max_chars: int = SCRAPE_MAX_CHARS,
) -> Tuple[str, bool]:
    """Keep content within max_chars, prioritizing sections relevant to focus_query."""
    if len(content) <= max_chars:
        return content, False

    if not focus_query or not focus_query.strip():
        return content[:max_chars], True

    keywords = {
        w.lower()
        for w in re.findall(r"[a-zA-Z0-9_+#.-]{3,}", focus_query)
        if w.lower() not in {"the", "and", "for", "with", "from", "that", "this", "what", "how"}
    }
    if not keywords:
        return content[:max_chars], True

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", content) if p.strip()]
    if len(paragraphs) <= 2:
        return content[:max_chars], True

    lead = paragraphs[0]
    scored: List[Tuple[int, int, str]] = []
    for idx, para in enumerate(paragraphs[1:], start=1):
        lower_p = para.lower()
        hits = sum(1 for kw in keywords if kw in lower_p)
        scored.append((hits, -idx, para))

    if not any(item[0] > 0 for item in scored):
        return content[:max_chars], True

    scored.sort(reverse=True)
    selected_indices = {0}
    used_chars = len(lead)

    for hits, neg_idx, para in scored:
        if hits == 0 and used_chars > max_chars * 0.6:
            break
        cost = len(para) + 2
        if used_chars + cost <= max_chars:
            selected_indices.add(-neg_idx)
            used_chars += cost

    ordered = [paragraphs[i] for i in sorted(selected_indices)]
    joined = "\n\n".join(ordered)
    if len(joined) > max_chars:
        joined = joined[:max_chars]
    return joined, True


def _read_via_worker(
    url: str,
    *,
    worker: Optional["BrowserWorker"] = None,
    timeout_seconds: float = BROWSER_VERIFY_TIMEOUT_SECONDS,
) -> ScrapeResult:
    active_worker = worker or get_browser_worker()
    page_res = active_worker.read_page(url, timeout_seconds=timeout_seconds)
    if not page_res.ok:
        return ScrapeResult(
            url=url,
            title=page_res.title,
            method="browser_worker",
            error=page_res.error or f"Failed to retrieve webpage at {url}.",
        )
    return ScrapeResult(
        url=url,
        title=page_res.title,
        content=page_res.content,
        method="browser_worker",
    )


def scrape_url(
    url: str,
    focus_query: Optional[str] = None,
    max_chars: int = SCRAPE_MAX_CHARS,
    *,
    worker: Optional["BrowserWorker"] = None,
    validate_url: bool = True,
) -> ScrapeResult:
    """Read a single URL through the native Playwright BrowserWorker."""
    if validate_url:
        is_valid, msg_or_url = validate_public_url(url)
        if not is_valid:
            return ScrapeResult(url=url, method="error", error=msg_or_url)
        clean_url = msg_or_url
    else:
        clean_url = url.strip()

    res = _read_via_worker(clean_url, worker=worker)
    if res.ok:
        focused, was_truncated = focus_and_truncate(
            res.content,
            focus_query=focus_query,
            max_chars=max_chars,
        )
        res.content = focused
        res.truncated = was_truncated
    return res


def scrape_urls(
    urls: List[str],
    focus_query: Optional[str] = None,
    max_chars_per_page: int = SCRAPE_MAX_CHARS,
    *,
    worker: Optional["BrowserWorker"] = None,
    validate_url: bool = True,
) -> List[ScrapeResult]:
    """Read multiple URLs via the shared BrowserWorker and return results in original order."""
    valid_urls: List[str] = []
    results_by_url: dict[str, ScrapeResult] = {}

    for u in urls:
        if validate_url:
            ok, msg_or_url = validate_public_url(u)
            if not ok:
                results_by_url[u] = ScrapeResult(url=u, method="error", error=msg_or_url)
                continue
            clean = msg_or_url
        else:
            clean = u.strip()
        if clean not in valid_urls:
            valid_urls.append(clean)

    if not valid_urls:
        return list(results_by_url.values())

    active_worker = worker or get_browser_worker()
    with ThreadPoolExecutor(max_workers=min(len(valid_urls), 4)) as executor:
        future_map = {
            executor.submit(_read_via_worker, u, worker=active_worker): u
            for u in valid_urls
        }
        for future in as_completed(future_map):
            u = future_map[future]
            try:
                res = future.result()
            except Exception as exc:
                res = ScrapeResult(url=u, method="browser_worker", error=str(exc))
            results_by_url[u] = res

    ordered_results: List[ScrapeResult] = []
    for u in valid_urls:
        res = results_by_url[u]
        if res.ok:
            focused, was_truncated = focus_and_truncate(
                res.content,
                focus_query=focus_query,
                max_chars=max_chars_per_page,
            )
            res.content = focused
            res.truncated = was_truncated
        ordered_results.append(res)

    return ordered_results
