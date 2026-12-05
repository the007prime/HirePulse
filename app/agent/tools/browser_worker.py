"""Dedicated single-worker Playwright/Chromium browser reader and vacancy observer."""
from __future__ import annotations

import asyncio
import concurrent.futures
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

from app.agent.tools.job_listings import (
    _APPLY_CONTROL_RE,
    _CLOSED_TEXT_RE,
    VacancyObservation,
    _extract_apply_links,
    _extract_req_ids,
    _has_embedded_apply_form,
    _is_generic_careers_destination,
    best_match,
    canonical_url,
    individual_posting_url,
    location_names,
    page_postings,
)
from app.agent.tools.scraper import extract_clean_content, validate_public_url

_LOGIN_GATE_RE = re.compile(
    r"\b(?:sign\s+in|log\s+in|create\s+an?\s+account)\b.{0,40}\b(?:apply|continue|view)\b|"
    r"\b(?:please\s+)?(?:sign\s+in|log\s+in)\s+to\s+(?:apply|continue)\b",
    re.I,
)
_INTERSTITIAL_RE = re.compile(
    r"verify you are human|checking your browser|just a moment\.\.\.|cf-browser-verification|ddos protection by",
    re.I,
)
_SIMILAR_JOBS_RE = re.compile(r"\b(?:similar|related|recommended|other)\s+(?:jobs|positions|openings|roles)\b", re.I)
_LOAD_MORE_RE = re.compile(r"^(?:load|show|view)\s+more(?:\s+jobs)?$", re.I)


@dataclass(frozen=True)
class SourceAdapter:
    """Optional site-specific locators and identity rules for a known employer layout."""

    source_id: str
    title_selector: str = "h1"
    description_selector: str = "main, article, [role='main'], body"
    apply_selector: str = "a[href], button:not([disabled])"
    closed_selector: str = ""
    load_more_selector: str = ""


@dataclass
class PageReadResult:
    url: str
    final_url: str = ""
    http_status: int | None = None
    title: str = ""
    content: str = ""
    html: str = ""
    error: str | None = None
    error_category: str | None = None
    retrieved_at: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.content.strip())


@dataclass
class DiscoveryResult:
    source_id: str
    start_url: str
    discovered_urls: list[str] = field(default_factory=list)
    completed: bool = False
    http_status: int | None = None
    error: str | None = None
    error_category: str | None = None
    rounds: int = 0


def _remaining_ms(deadline: float, minimum: int = 250) -> int:
    return max(minimum, int((deadline - time.monotonic()) * 1000))


def _strip_noise_sections(soup: BeautifulSoup) -> BeautifulSoup:
    for elem in soup(["script", "style", "nav", "footer", "header"]):
        elem.decompose()
    for section in list(soup.find_all(["section", "aside", "div"])):
        heading = section.find(["h2", "h3", "h4"])
        if heading and _SIMILAR_JOBS_RE.search(heading.get_text(" ", strip=True)):
            section.decompose()
    return soup


def _is_login_or_interstitial(soup: BeautifulSoup, text: str) -> str | None:
    if _INTERSTITIAL_RE.search(text):
        return "interstitial"
    if soup.select_one("input[type='password']") and _LOGIN_GATE_RE.search(text):
        return "login_walled"
    if _LOGIN_GATE_RE.search(text) and not soup.find("h1"):
        return "login_walled"
    return None


def _extract_section_text(soup: BeautifulSoup, keywords: tuple[str, ...]) -> str:
    chunks: list[str] = []
    for heading in soup.find_all(["h2", "h3", "h4", "strong"]):
        label = heading.get_text(" ", strip=True).casefold()
        if any(k in label for k in keywords):
            nxt = heading.find_next_sibling(["ul", "ol", "p", "div"])
            if nxt:
                chunks.append(nxt.get_text(" ", strip=True))
    return " ".join(chunks).strip()


class BrowserWorker:
    """Single-threaded warm Chromium worker with isolated contexts and bounded queue."""

    def __init__(
        self,
        *,
        max_queue_size: int = 16,
        allow_private_network: bool = False,
        allowed_hosts: set[str] | tuple[str, ...] | None = None,
        url_validator: Callable[[str], tuple[bool, str]] | None = None,
        headless: bool = True,
    ) -> None:
        self._max_queue_size = max(1, max_queue_size)
        self._allow_private_network = allow_private_network
        self._allowed_hosts = {h.lower() for h in (allowed_hosts or ())}
        self._url_validator = url_validator or validate_public_url
        self._headless = headless

        self._queue: queue.Queue = queue.Queue(maxsize=self._max_queue_size)
        self._closed = False
        self._active_contexts = 0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._worker_loop, name="hirepulse-browser-worker", daemon=True)
        self._thread.start()

    @property
    def active_contexts(self) -> int:
        with self._lock:
            return self._active_contexts

    def _check_destination(self, target_url: str, *, allow_subresource_http: bool = False) -> tuple[bool, str]:
        parts = urlsplit(target_url)
        scheme = parts.scheme.lower()
        if scheme in {"data", "blob", "about"}:
            return True, target_url
        allowed_schemes = {"https", "http"} if (self._allow_private_network or allow_subresource_http) else {"https"}
        if scheme not in allowed_schemes:
            return False, f"Disallowed scheme: {scheme}"
        host = (parts.hostname or "").lower()
        if not host:
            return False, "Missing hostname"
        if self._allowed_hosts and host not in self._allowed_hosts:
            return False, f"Host {host} not in allowlist"
        if self._allow_private_network:
            return True, target_url
        return self._url_validator(target_url)

    def _launch_browser(self, playwright):
        return playwright.chromium.launch(headless=self._headless)

    def _worker_loop(self) -> None:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = None
            try:
                browser = self._launch_browser(p)
                while True:
                    task = self._queue.get()
                    if task is None:
                        break
                    kind, payload, deadline, fut = task
                    if fut.cancelled() or time.monotonic() >= deadline:
                        if not fut.done():
                            fut.set_result(self._timeout_result(kind, payload))
                        continue

                    try:
                        if browser is None or not browser.is_connected():
                            browser = self._launch_browser(p)
                        res = self._execute_task(browser, kind, payload, deadline)
                    except Exception as exc:
                        # Replace crashed browser and allow at most 1 retry if budget remains
                        try:
                            if browser is not None:
                                browser.close()
                        except Exception:
                            pass
                        browser = None
                        if time.monotonic() + 1.5 < deadline:
                            try:
                                browser = self._launch_browser(p)
                                res = self._execute_task(browser, kind, payload, deadline)
                            except Exception as retry_exc:
                                res = self._error_result(kind, payload, "browser_crash", str(retry_exc))
                        else:
                            res = self._error_result(kind, payload, "browser_crash", str(exc))

                    if not fut.done():
                        fut.set_result(res)
            finally:
                if browser is not None:
                    try:
                        browser.close()
                    except Exception:
                        pass

    def _timeout_result(self, kind: str, payload: dict):
        return self._error_result(kind, payload, "timeout", "Operation exceeded deadline.")

    def _error_result(self, kind: str, payload: dict, category: str, message: str):
        if kind == "verify":
            return VacancyObservation(
                source_id=payload["source_id"],
                original_url=payload["url"],
                final_detail_url=payload["url"],
                error_category=category,
                apply_error=message,
            )
        if kind == "discover":
            return DiscoveryResult(
                source_id=payload["source_id"],
                start_url=payload["url"],
                completed=False,
                error=message,
                error_category=category,
            )
        return PageReadResult(url=payload["url"], error=message, error_category=category)

    def _new_isolated_context(self, browser, blocked_reasons: list[str]):
        context = browser.new_context(
            accept_downloads=False,
            service_workers="block",
        )
        with self._lock:
            self._active_contexts += 1

        def _route_handler(route):
            req = route.request
            ok, reason = self._check_destination(req.url)
            if not ok:
                try:
                    if req.is_navigation_request() and req.frame == req.frame.page.main_frame:
                        blocked_reasons.append(reason)
                except Exception:
                    blocked_reasons.append(reason)
                route.abort("blockedbyclient")
                return
            route.continue_()

        context.route("**/*", _route_handler)
        return context

    def _close_context(self, context) -> None:
        try:
            context.close()
        finally:
            with self._lock:
                self._active_contexts = max(0, self._active_contexts - 1)

    def _execute_task(self, browser, kind: str, payload: dict, deadline: float):
        if kind == "verify":
            return self._run_verify(browser, payload, deadline)
        if kind == "read":
            return self._run_read(browser, payload, deadline)
        if kind == "discover":
            return self._run_discover(browser, payload, deadline)
        raise ValueError(f"Unknown task kind: {kind}")

    def _navigate_and_wait(self, page, url: str, deadline: float, extra_selector: str = "") -> tuple[int | None, str, dict[str, str]]:
        resp = page.goto(url, wait_until="domcontentloaded", timeout=_remaining_ms(deadline))
        status = resp.status if resp is not None else None
        headers = resp.headers if resp is not None else {}
        if status is not None and (status in {403, 404, 410, 429} or status >= 500):
            return status, page.url, headers

        wait_budget = min(3500, _remaining_ms(deadline))
        js_pred = """(extraSel) => {
            if (document.querySelector('script[type="application/ld+json"]')) return true;
            const h1 = document.querySelector('h1, [role="heading"][aria-level="1"]');
            if (h1 && h1.innerText && h1.innerText.trim().length > 0) return true;
            if (extraSel && document.querySelector(extraSel)) return true;
            const txt = (document.body && document.body.innerText) || '';
            if (/no longer (?:accepting|available)|position (?:has been|is) filled|posting (?:has )?expired/i.test(txt)) return true;
            if (/verify you are human|sign in to apply|log in to apply/i.test(txt)) return true;
            return false;
        }"""
        try:
            page.wait_for_function(js_pred, arg=extra_selector, timeout=wait_budget)
        except Exception:
            pass
        return status, page.url, headers

    def _inspect_apply_destination_page(self, dest_page, detail_title: str, detail_reqs: set[str], deadline: float) -> tuple[str, str | None, str | None]:
        """Inspect an opened apply page/tab/iframe without ever filling or submitting."""
        try:
            dest_final = dest_page.url
            if _is_generic_careers_destination(dest_final):
                return "generic_index", None, f"Redirected to generic careers index: {dest_final}"
            try:
                dest_page.wait_for_function(
                    "() => !!(document.querySelector('h1, form') || (document.body && document.body.innerText.length > 40))",
                    timeout=min(2500, _remaining_ms(deadline)),
                )
            except Exception:
                pass
            html = dest_page.content()
            soup = _strip_noise_sections(BeautifulSoup(html, "html.parser"))
            text = soup.get_text(" ", strip=True)
            gate = _is_login_or_interstitial(soup, text)
            if gate:
                return "login_walled", None, f"Application gated by {gate}"
            if _CLOSED_TEXT_RE.search(text):
                return "closed", None, "Application destination shows vacancy closed"

            dest_reqs = _extract_req_ids(text)
            if detail_reqs and dest_reqs and not detail_reqs.intersection(dest_reqs):
                return "mismatch", None, f"Conflicting requisition IDs at apply step: {sorted(dest_reqs)}"

            dest_h1 = soup.find("h1")
            raw_h1 = dest_h1.get_text(" ", strip=True) if dest_h1 else ""
            if raw_h1 and detail_title:
                cleaned_h1 = re.sub(r"^apply(?:\s+now)?(?:\s+(?:for|to))?[:\s-]+", "", raw_h1, flags=re.I).strip()
                title_ok = (
                    detail_title.casefold() in raw_h1.casefold()
                    or cleaned_h1.casefold() in detail_title.casefold()
                    or best_match([detail_title], cleaned_h1) is not None
                )
                if not title_ok and not (detail_reqs and detail_reqs.intersection(dest_reqs)):
                    return "mismatch", None, f"Apply heading '{raw_h1}' does not match '{detail_title}'"

            has_form = _has_embedded_apply_form(soup)
            if has_form or (detail_reqs and detail_reqs.intersection(dest_reqs)) or raw_h1:
                ev = raw_h1 or (sorted(detail_reqs & dest_reqs)[0] if (detail_reqs & dest_reqs) else dest_final)
                return "open", f"apply_page:{ev}", None
            return "unavailable", None, "Application destination lacked vacancy identity or form"
        except Exception as exc:
            return "unavailable", None, str(exc)

    def _inspect_apply_control(
        self,
        context,
        page,
        final_url: str,
        detail_title: str,
        detail_reqs: set[str],
        soup: BeautifulSoup,
        deadline: float,
    ) -> tuple[str, str | None, str | None, bool, str | None]:
        """Return (apply_status, apply_destination, apply_final_url, embedded_form, identity_evidence)."""
        if _has_embedded_apply_form(soup):
            return "open", final_url, final_url, True, f"embedded_form:{detail_title}"

        apply_links = _extract_apply_links(soup, final_url)
        for target_url in apply_links:
            if _is_generic_careers_destination(target_url):
                continue
            ok, _ = self._check_destination(target_url)
            if not ok:
                continue
            dest_page = context.new_page()
            try:
                status, dest_final, _ = self._navigate_and_wait(dest_page, target_url, deadline, extra_selector="form")
                if status is not None and (status in {403, 404, 410, 429} or status >= 500):
                    continue
                a_status, identity, _err = self._inspect_apply_destination_page(dest_page, detail_title, detail_reqs, deadline)
                if a_status == "open":
                    return "open", target_url, dest_final, False, identity
                if a_status in {"closed", "mismatch", "generic_index", "login_walled"}:
                    return a_status, target_url, dest_final, False, None
            except Exception:
                continue
            finally:
                try:
                    dest_page.close()
                except Exception:
                    pass

        if apply_links:
            return "generic_index" if all(_is_generic_careers_destination(u) for u in apply_links) else "unavailable", apply_links[0], None, False, None

        # Navigation-only Apply button (not inside an existing form): inspect modal, iframe, or popup tab
        btn_locator = page.locator("button:not([disabled]):not([type='submit'])").filter(has_text=_APPLY_CONTROL_RE)
        if btn_locator.count() == 0:
            return "unavailable", None, None, False, None

        first_btn = btn_locator.first
        before_url = page.url
        popup_page = None
        try:
            with context.expect_page(timeout=1200) as popup_info:
                first_btn.click(timeout=min(2000, _remaining_ms(deadline)))
            popup_page = popup_info.value
        except Exception:
            popup_page = None

        if popup_page is not None:
            try:
                try:
                    popup_page.wait_for_load_state("domcontentloaded", timeout=min(2500, _remaining_ms(deadline)))
                except Exception:
                    pass
                a_status, identity, _ = self._inspect_apply_destination_page(popup_page, detail_title, detail_reqs, deadline)
                return a_status, popup_page.url, popup_page.url, False, identity
            finally:
                try:
                    popup_page.close()
                except Exception:
                    pass

        # Check in-page modal, iframe, or same-tab navigation
        try:
            page.wait_for_function(
                """(prevUrl) => {
                    if (window.location.href !== prevUrl) return true;
                    if (document.querySelector('[role="dialog"], [aria-modal="true"], .modal')) return true;
                    if (document.querySelector('iframe')) return true;
                    return false;
                }""",
                arg=before_url,
                timeout=min(1500, _remaining_ms(deadline)),
            )
        except Exception:
            pass

        if page.url != before_url:
            a_status, identity, _ = self._inspect_apply_destination_page(page, detail_title, detail_reqs, deadline)
            return a_status, page.url, page.url, False, identity

        modal = page.locator('[role="dialog"], [aria-modal="true"], .modal').first
        if modal.count() > 0 and modal.is_visible():
            modal_html = modal.inner_html()
            modal_soup = BeautifulSoup(modal_html, "html.parser")
            modal_text = modal_soup.get_text(" ", strip=True)
            modal_reqs = _extract_req_ids(modal_text)
            if detail_reqs and modal_reqs and not detail_reqs.intersection(modal_reqs):
                return "mismatch", before_url, before_url, False, None
            if _has_embedded_apply_form(modal_soup) and (
                not detail_title or detail_title.casefold() in modal_text.casefold() or bool(detail_reqs & modal_reqs)
            ):
                return "open", before_url, before_url, True, f"modal_form:{detail_title}"

        for frame in page.frames:
            if frame == page.main_frame:
                continue
            try:
                f_html = frame.content()
                f_soup = BeautifulSoup(f_html, "html.parser")
                f_text = f_soup.get_text(" ", strip=True)
                f_reqs = _extract_req_ids(f_text)
                if detail_reqs and f_reqs and not detail_reqs.intersection(f_reqs):
                    return "mismatch", frame.url or before_url, frame.url or before_url, False, None
                if _has_embedded_apply_form(f_soup) and (
                    not detail_title or detail_title.casefold() in f_text.casefold() or bool(detail_reqs & f_reqs)
                ):
                    return "open", frame.url or before_url, frame.url or before_url, True, f"iframe_form:{detail_title}"
            except Exception:
                continue

        return "unavailable", None, None, False, None

    def _run_verify(self, browser, payload: dict, deadline: float) -> VacancyObservation:
        url = payload["url"]
        source_id = payload["source_id"]
        adapter: SourceAdapter | None = payload.get("adapter")
        ok, reason = self._check_destination(url)
        if not ok:
            return VacancyObservation(
                source_id=source_id,
                original_url=url,
                final_detail_url=url,
                error_category="blocked_destination",
                apply_error=reason,
            )

        blocked_reasons: list[str] = []
        context = self._new_isolated_context(browser, blocked_reasons)
        try:
            page = context.new_page()
            try:
                status, final_url, headers = self._navigate_and_wait(
                    page,
                    url,
                    deadline,
                    extra_selector=adapter.title_selector if adapter else "",
                )
            except Exception as exc:
                msg = str(exc)
                cat = "timeout" if "timeout" in msg.lower() else ("blocked_destination" if blocked_reasons else "network_error")
                return VacancyObservation(
                    source_id=source_id,
                    original_url=url,
                    final_detail_url=url,
                    error_category=cat,
                    apply_error=blocked_reasons[0] if blocked_reasons else msg,
                )

            retrieved_at = datetime.now(timezone.utc).isoformat()
            retry_after = headers.get("retry-after") if headers else None

            if status is not None and (status in {403, 404, 410, 429} or status >= 500):
                return VacancyObservation(
                    source_id=source_id,
                    original_url=url,
                    final_detail_url=final_url,
                    http_status=status,
                    retrieved_at=retrieved_at,
                    retry_after=retry_after,
                )

            html = page.content()
            raw_soup = BeautifulSoup(html, "html.parser")
            postings = page_postings(raw_soup)
            cleaned_soup = _strip_noise_sections(BeautifulSoup(html, "html.parser"))
            body_text = cleaned_soup.get_text(" ", strip=True)

            gate = _is_login_or_interstitial(cleaned_soup, body_text)
            if gate:
                return VacancyObservation(
                    source_id=source_id,
                    original_url=url,
                    final_detail_url=final_url,
                    http_status=status,
                    retrieved_at=retrieved_at,
                    login_walled=(gate == "login_walled"),
                    error_category=gate if gate != "login_walled" else None,
                )

            closed_match = _CLOSED_TEXT_RE.search(body_text)
            closed_msg = closed_match.group(0) if closed_match else None

            title = None
            employer = None
            raw_expiry = None
            date_posted = None
            work_mode_text = ""
            allowed_locations = ""
            responsibilities = ""
            experience_reqs = ""
            employment_type = ""
            requisition_id = None

            if len(postings) == 1:
                job = postings[0]
                title = job.get("title") if isinstance(job.get("title"), str) else None
                org = job.get("hiringOrganization")
                employer = org.get("name") if isinstance(org, dict) else None
                raw_expiry = job.get("validThrough")
                date_posted = job.get("datePosted")
                employment_type = str(job.get("employmentType") or "")
                ident = job.get("identifier")
                if isinstance(ident, dict) and ident.get("value"):
                    requisition_id = str(ident["value"])
                remote = str(job.get("jobLocationType", "")).upper() == "TELECOMMUTE"
                work_mode_text = "Remote" if remote else ""
                geo = job.get("applicantLocationRequirements") if remote else job.get("jobLocation")
                allowed_locations = location_names(geo)
                responsibilities = BeautifulSoup(str(job.get("description", "")), "html.parser").get_text(" ", strip=True)

            if not title:
                title_el = cleaned_soup.select_one(adapter.title_selector if adapter else "h1")
                if title_el:
                    title = title_el.get_text(" ", strip=True)
            if not employer:
                emp_el = raw_soup.select_one('[itemprop="hiringOrganization"], meta[property="og:site_name"]')
                if emp_el:
                    employer = (emp_el.get("content") or emp_el.get_text(" ", strip=True)) or None
            if not allowed_locations:
                loc_el = cleaned_soup.select_one('[itemprop="jobLocation"]')
                if loc_el:
                    allowed_locations = loc_el.get_text(" ", strip=True)
            if not responsibilities:
                desc_el = cleaned_soup.select_one(adapter.description_selector) if adapter else cleaned_soup
                responsibilities = (desc_el or cleaned_soup).get_text(" ", strip=True)
            if not experience_reqs:
                experience_reqs = _extract_section_text(cleaned_soup, ("requirement", "qualification", "experience")) or responsibilities

            reqs_in_page = _extract_req_ids(body_text)
            if not requisition_id and reqs_in_page:
                requisition_id = sorted(reqs_in_page)[0]

            if closed_msg:
                apply_status, apply_dest, apply_final, embedded, apply_ev = ("closed", None, None, False, None)
            else:
                apply_status, apply_dest, apply_final, embedded, apply_ev = self._inspect_apply_control(
                    context,
                    page,
                    final_url,
                    title or "",
                    reqs_in_page | ({requisition_id.upper()} if requisition_id else set()),
                    cleaned_soup,
                    deadline,
                )

            return VacancyObservation(
                source_id=source_id,
                original_url=url,
                final_detail_url=final_url,
                employer=employer,
                title=title,
                requisition_id=requisition_id,
                http_status=status,
                retrieved_at=retrieved_at,
                closed_message=closed_msg,
                raw_expiry=str(raw_expiry) if raw_expiry is not None else None,
                date_posted=str(date_posted) if date_posted is not None else None,
                apply_destination=apply_dest,
                apply_final_url=apply_final,
                apply_form_embedded=embedded,
                apply_identity_evidence=apply_ev,
                apply_status=apply_status,
                responsibilities=responsibilities,
                experience_requirements=experience_reqs,
                employment_type=employment_type,
                work_mode_text=work_mode_text,
                allowed_locations=allowed_locations,
            )
        finally:
            self._close_context(context)

    def _run_read(self, browser, payload: dict, deadline: float) -> PageReadResult:
        url = payload["url"]
        ok, reason = self._check_destination(url)
        if not ok:
            return PageReadResult(url=url, error=reason, error_category="blocked_destination")
        blocked_reasons: list[str] = []
        context = self._new_isolated_context(browser, blocked_reasons)
        try:
            page = context.new_page()
            try:
                status, final_url, _ = self._navigate_and_wait(page, url, deadline)
            except Exception as exc:
                msg = str(exc)
                cat = "timeout" if "timeout" in msg.lower() else ("blocked_destination" if blocked_reasons else "network_error")
                return PageReadResult(url=url, error=blocked_reasons[0] if blocked_reasons else msg, error_category=cat)

            html = page.content()
            title, text = extract_clean_content(html)
            return PageReadResult(
                url=url,
                final_url=final_url,
                http_status=status,
                title=title,
                content=text,
                html=html,
                error=(f"HTTP {status}" if status and status >= 400 else None),
                retrieved_at=datetime.now(timezone.utc).isoformat(),
            )
        finally:
            self._close_context(context)

    def _run_discover(self, browser, payload: dict, deadline: float) -> DiscoveryResult:
        source_id = payload["source_id"]
        url = payload["url"]
        max_rounds = payload.get("max_rounds", 5)
        strategy = payload.get("pagination", "none")
        load_more_selector = payload.get("load_more_selector", "")

        ok, reason = self._check_destination(url)
        if not ok:
            return DiscoveryResult(source_id=source_id, start_url=url, error=reason, error_category="blocked_destination")

        blocked_reasons: list[str] = []
        context = self._new_isolated_context(browser, blocked_reasons)
        try:
            page = context.new_page()
            try:
                status, final_url, _ = self._navigate_and_wait(page, url, deadline)
            except Exception as exc:
                return DiscoveryResult(source_id=source_id, start_url=url, error=str(exc), error_category="timeout")

            if status is not None and status >= 400:
                return DiscoveryResult(source_id=source_id, start_url=url, http_status=status, error=f"HTTP {status}")

            discovered: list[str] = []
            seen: set[str] = set()

            def _collect_current_links() -> int:
                soup = BeautifulSoup(page.content(), "html.parser")
                added = 0
                for a in soup.select("a[href]"):
                    resolved = canonical_url(urljoin(page.url, str(a["href"])))
                    if not resolved or not individual_posting_url(resolved):
                        continue
                    if resolved not in seen:
                        seen.add(resolved)
                        discovered.append(resolved)
                        added += 1
                return added

            _collect_current_links()
            rounds = 1
            completed = strategy == "none"

            while strategy in {"load_more", "infinite_scroll"} and rounds < max_rounds and time.monotonic() + 0.5 < deadline:
                prev_anchor_count = len(BeautifulSoup(page.content(), "html.parser").select("a[href]"))
                if strategy == "load_more":
                    btn = (
                        page.locator(load_more_selector).first
                        if load_more_selector
                        else page.locator("button:not([disabled]), a").filter(has_text=_LOAD_MORE_RE).first
                    )
                    if btn.count() == 0 or not btn.is_visible():
                        completed = True
                        break
                    btn.click(timeout=min(2000, _remaining_ms(deadline)))
                else:
                    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")

                try:
                    page.wait_for_function(
                        """(prevCount) => document.querySelectorAll('a[href]').length > prevCount""",
                        arg=prev_anchor_count,
                        timeout=min(1500, _remaining_ms(deadline)),
                    )
                except Exception:
                    pass

                added = _collect_current_links()
                rounds += 1
                if added == 0:
                    completed = True
                    break

            return DiscoveryResult(
                source_id=source_id,
                start_url=final_url,
                discovered_urls=discovered,
                completed=completed,
                http_status=status,
                rounds=rounds,
            )
        finally:
            self._close_context(context)

    def _submit(self, kind: str, payload: dict, timeout_seconds: float):
        if self._closed:
            return self._error_result(kind, payload, "worker_closed", "BrowserWorker is closed.")
        deadline = time.monotonic() + max(0.5, timeout_seconds)
        fut: concurrent.futures.Future = concurrent.futures.Future()
        try:
            self._queue.put_nowait((kind, payload, deadline, fut))
        except queue.Full:
            return self._error_result(kind, payload, "queue_full", "Browser verification queue is full.")
        try:
            return fut.result(timeout=max(0.5, deadline - time.monotonic() + 1.0))
        except concurrent.futures.TimeoutError:
            fut.cancel()
            return self._timeout_result(kind, payload)

    def verify_vacancy(
        self,
        url: str,
        *,
        source_id: str = "default",
        purpose: str = "verify_vacancy",
        timeout_seconds: float = 10.0,
        adapter: SourceAdapter | None = None,
    ) -> VacancyObservation:
        return self._submit(
            "verify",
            {"url": url, "source_id": source_id, "purpose": purpose, "adapter": adapter},
            timeout_seconds,
        )

    async def averify_vacancy(
        self,
        url: str,
        *,
        source_id: str = "default",
        purpose: str = "verify_vacancy",
        timeout_seconds: float = 10.0,
        adapter: SourceAdapter | None = None,
    ) -> VacancyObservation:
        return await asyncio.to_thread(
            self.verify_vacancy,
            url,
            source_id=source_id,
            purpose=purpose,
            timeout_seconds=timeout_seconds,
            adapter=adapter,
        )

    def read_page(self, url: str, *, purpose: str = "read_page", timeout_seconds: float = 10.0) -> PageReadResult:
        return self._submit("read", {"url": url, "purpose": purpose}, timeout_seconds)

    async def aread_page(self, url: str, *, purpose: str = "read_page", timeout_seconds: float = 10.0) -> PageReadResult:
        return await asyncio.to_thread(self.read_page, url, purpose=purpose, timeout_seconds=timeout_seconds)

    def discover_links(
        self,
        url: str,
        *,
        source_id: str = "default",
        pagination: str = "none",
        load_more_selector: str = "",
        max_rounds: int = 5,
        timeout_seconds: float = 12.0,
    ) -> DiscoveryResult:
        return self._submit(
            "discover",
            {
                "url": url,
                "source_id": source_id,
                "pagination": pagination,
                "load_more_selector": load_more_selector,
                "max_rounds": max_rounds,
            },
            timeout_seconds,
        )

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        self._thread.join(timeout=5.0)
