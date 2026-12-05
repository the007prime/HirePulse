"""Configured employer career catalog, background refresh, and per-role discovery/verification."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.parse import urlsplit

from app.agent.tools.browser_worker import BrowserWorker, SourceAdapter
from app.agent.tools.job_listings import (
    StructuredJobQuery,
    VacancyObservation,
    build_verified_shortlist,
    canonical_url,
    verify_vacancy_observation,
)
from app.memory.job_store import InMemoryJobStore


@dataclass(frozen=True)
class SourceConfig:
    source_id: str
    employer: str
    start_url: str
    allowed_hosts: tuple[str, ...] = ()
    pagination: str = "none"
    load_more_selector: str = ""
    tenant: str | None = None
    adapter: SourceAdapter | None = None


def load_configured_sources(raw_json: str | None = None) -> list[SourceConfig]:
    """Parse configured employer boards from JOB_SOURCES_JSON (empty list when unset)."""
    payload = raw_json if raw_json is not None else os.getenv("JOB_SOURCES_JSON", "")
    if not payload or not payload.strip():
        return []
    try:
        items = json.loads(payload)
    except ValueError:
        return []
    if not isinstance(items, list):
        return []
    sources: list[SourceConfig] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("start_url") or not item.get("source_id"):
            continue
        start_url = str(item["start_url"])
        default_host = (urlsplit(start_url).hostname or "").lower()
        hosts = tuple(dict.fromkeys([*(item.get("allowed_hosts") or []), *([default_host] if default_host else [])]))
        adapter_cfg = item.get("adapter") if isinstance(item.get("adapter"), dict) else None
        adapter = (
            SourceAdapter(
                source_id=str(item["source_id"]),
                title_selector=adapter_cfg.get("title_selector", "h1"),
                description_selector=adapter_cfg.get("description_selector", "main, article, [role='main'], body"),
                apply_selector=adapter_cfg.get("apply_selector", "a[href], button:not([disabled])"),
                closed_selector=adapter_cfg.get("closed_selector", ""),
                load_more_selector=adapter_cfg.get("load_more_selector", ""),
            )
            if adapter_cfg
            else None
        )
        sources.append(
            SourceConfig(
                source_id=str(item["source_id"]),
                employer=str(item.get("employer") or item["source_id"]),
                start_url=start_url,
                allowed_hosts=hosts,
                pagination=str(item.get("pagination") or "none"),
                load_more_selector=str(item.get("load_more_selector") or ""),
                tenant=item.get("tenant"),
                adapter=adapter,
            )
        )
    return sources


class BrowserJobDiscovery:
    """Coordinate catalog crawling, freshness rechecks, and per-role budgets using BrowserWorker."""

    def __init__(
        self,
        worker: BrowserWorker,
        sources: list[SourceConfig],
        *,
        store: Optional[InMemoryJobStore] = None,
        freshness_seconds: int = 900,
    ) -> None:
        self.worker = worker
        self.sources = list(sources)
        self.store = store or InMemoryJobStore()
        self.freshness_seconds = freshness_seconds
        self._lock = threading.Lock()
        self._discovered_urls: dict[str, list[str]] = {}

        for src in self.sources:
            self.store.upsert_source(
                src.source_id,
                src.employer,
                src.start_url,
                tenant=src.tenant,
                allowed_hosts=src.allowed_hosts,
                pagination=src.pagination,
            )

    def _source_by_id(self, source_id: str) -> Optional[SourceConfig]:
        return next((s for s in self.sources if s.source_id == source_id), None)

    def refresh_source(self, source: SourceConfig, *, timeout_seconds: float = 10.0, now: datetime | None = None) -> tuple[bool, str | None]:
        now_dt = now or datetime.now(timezone.utc)
        src_row = self.store.sources.get(source.source_id) or {}
        next_retry = src_row.get("next_retry")
        if isinstance(next_retry, datetime) and next_retry > now_dt:
            return False, src_row.get("failure_reason") or "backoff"

        disc = self.worker.discover_links(
            source.start_url,
            source_id=source.source_id,
            pagination=source.pagination,
            load_more_selector=source.load_more_selector,
            timeout_seconds=timeout_seconds,
        )
        if disc.error or (disc.http_status and disc.http_status >= 400):
            backoff = now_dt + timedelta(seconds=60)
            reason = disc.error or f"http_{disc.http_status}"
            self.store.upsert_source(
                source.source_id,
                source.employer,
                source.start_url,
                tenant=source.tenant,
                allowed_hosts=source.allowed_hosts,
                pagination=source.pagination,
                crawl_state="error",
                next_retry=backoff,
                failure_reason=reason,
            )
            return False, reason

        with self._lock:
            self._discovered_urls[source.source_id] = list(disc.discovered_urls)

        seen_set = {canonical_url(u) for u in disc.discovered_urls if canonical_url(u)}
        self.store.mark_missing_after_scan(source.source_id, seen_set, complete_scan=disc.completed)
        self.store.upsert_source(
            source.source_id,
            source.employer,
            source.start_url,
            tenant=source.tenant,
            allowed_hosts=source.allowed_hosts,
            pagination=source.pagination,
            crawl_state="complete" if disc.completed else "partial",
            last_successful_scan=now_dt,
            next_retry=None,
            failure_reason=None,
        )
        return True, None

    def _fresh_cached_observations(self, now_dt: datetime) -> list[VacancyObservation]:
        fresh: list[VacancyObservation] = []
        for row in self.store.vacancies.values():
            obs = row.get("observation")
            if not isinstance(obs, VacancyObservation):
                continue
            v_at = row.get("verified_at")
            if row.get("needs_recheck") or v_at is None:
                continue
            if (now_dt - v_at).total_seconds() <= self.freshness_seconds:
                fresh.append(obs)
        return fresh

    def search_and_verify(
        self,
        query: StructuredJobQuery,
        *,
        per_role_limit: int = 5,
        max_candidates_per_role: int = 4,
        deadline_seconds: float = 18.0,
        now: datetime | None = None,
        owner_id: str = "session",
    ) -> dict:
        now_dt = now or datetime.now(timezone.utc)
        deadline = time.monotonic() + deadline_seconds
        unavailable_sources: list[str] = []

        if not self.sources:
            return {
                "status": "sources_unavailable",
                "listings": [],
                "roles": [{"role": r, "outcome": "sources_unavailable", "verified_count": 0} for r in query.roles],
                "checked_candidates": 0,
                "unknown_count": 0,
                "retry_candidates": [],
                "coverage_summary": "No employer job boards are configured.",
            }

        # 1. Discover links for sources not yet scanned in this catalog
        for src in self.sources:
            if time.monotonic() + 1.0 >= deadline:
                break
            with self._lock:
                already = src.source_id in self._discovered_urls
            if not already:
                ok, _ = self.refresh_source(src, timeout_seconds=min(8.0, max(1.0, deadline - time.monotonic())), now=now_dt)
                if not ok:
                    unavailable_sources.append(src.source_id)

        # 2. Collect candidate URLs across sources (fresh cache + discovered)
        candidate_pairs: list[tuple[SourceConfig, str]] = []
        seen_urls: set[str] = set()
        for src in self.sources:
            with self._lock:
                urls = list(self._discovered_urls.get(src.source_id, ()))
            for u in urls:
                cu = canonical_url(u)
                if cu and cu not in seen_urls:
                    seen_urls.add(cu)
                    candidate_pairs.append((src, cu))

        # Check which URLs already have a fresh verified record
        fresh_obs_by_url: dict[str, VacancyObservation] = {}
        for obs in self._fresh_cached_observations(now_dt):
            cu = canonical_url(obs.final_detail_url or obs.original_url)
            if cu:
                fresh_obs_by_url[cu] = obs

        # 3. Verify stale/unverified candidates fairly across roles (and backfill if a role has 0 matches)
        collected_obs: list[VacancyObservation] = list(fresh_obs_by_url.values())
        verified_urls = set(fresh_obs_by_url)
        to_check = [(src, u) for (src, u) in candidate_pairs if u not in verified_urls]
        budget = max(1, max_candidates_per_role * max(1, len(query.roles)))

        for src, target_url in to_check[:budget]:
            if time.monotonic() + 0.8 >= deadline:
                break
            rem = max(1.0, min(8.0, deadline - time.monotonic()))
            obs = self.worker.verify_vacancy(
                target_url,
                source_id=src.source_id,
                timeout_seconds=rem,
                adapter=src.adapter,
            )
            verdict = verify_vacancy_observation(obs, query, now=now_dt)
            if self.store.acquire_lease(verdict.job_id, owner_id, now=now_dt):
                try:
                    self.store.upsert_vacancy(obs, verdict, now=now_dt)
                finally:
                    self.store.release_lease(verdict.job_id, owner_id)
            collected_obs.append(obs)
            if obs.error_category in {"timeout", "network_error", "browser_crash", "rate_limited"}:
                if src.source_id not in unavailable_sources:
                    unavailable_sources.append(src.source_id)

        failed_roles = set(query.roles) if len(unavailable_sources) == len(self.sources) else set()
        result = build_verified_shortlist(
            collected_obs,
            query,
            now=now_dt,
            freshness_seconds=self.freshness_seconds,
            per_role_limit=per_role_limit,
            failed_roles=failed_roles,
        )
        if unavailable_sources and not result["listings"]:
            result["status"] = "sources_unavailable" if len(unavailable_sources) == len(self.sources) else "partial"
        elif unavailable_sources:
            result["status"] = "partial"

        result["coverage_summary"] = (
            f"Checked {len(self.sources)} configured employer board(s); "
            f"{len(unavailable_sources)} unavailable."
            if unavailable_sources
            else f"Checked {len(self.sources)} configured employer board(s)."
        )
        return result
