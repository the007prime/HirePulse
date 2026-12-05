"""PostgreSQL persistence & in-memory repository for job sources, verified vacancies, leases, and telemetry."""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from app.agent.tools.job_listings import (
    VacancyObservation,
    VacancyVerdict,
    canonical_url,
    stable_job_id,
)

logger = logging.getLogger(__name__)


def init_job_tables(cur) -> None:
    """Create job verification tables and indexes idempotently inside an active cursor."""
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS job_sources (
            source_id TEXT PRIMARY KEY,
            employer TEXT NOT NULL,
            seed_url TEXT NOT NULL,
            tenant TEXT,
            allowed_hosts JSONB NOT NULL DEFAULT '[]'::jsonb,
            pagination TEXT NOT NULL DEFAULT 'none',
            crawl_state TEXT NOT NULL DEFAULT 'idle',
            last_successful_scan TIMESTAMPTZ,
            next_retry TIMESTAMPTZ,
            failure_reason TEXT,
            updated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS job_vacancies (
            internal_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL REFERENCES job_sources(source_id) ON DELETE CASCADE,
            external_req_id TEXT,
            canonical_url TEXT NOT NULL,
            url_aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
            employer TEXT,
            title TEXT,
            normalized_fields JSONB NOT NULL DEFAULT '{}'::jsonb,
            status TEXT NOT NULL,
            last_seen TIMESTAMPTZ NOT NULL,
            verified_at TIMESTAMPTZ,
            attempt_at TIMESTAMPTZ NOT NULL,
            evidence_fingerprint TEXT,
            evidence_excerpts JSONB NOT NULL DEFAULT '{}'::jsonb,
            needs_recheck BOOLEAN NOT NULL DEFAULT FALSE,
            lease_owner TEXT,
            lease_expires_at TIMESTAMPTZ
        );
        """
    )
    cur.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_job_vacancies_source_req
        ON job_vacancies (source_id, external_req_id)
        WHERE external_req_id IS NOT NULL;
        """
    )
    cur.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS uq_job_vacancies_source_url
        ON job_vacancies (source_id, canonical_url);
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS job_query_outcomes (
            id BIGSERIAL PRIMARY KEY,
            thread_id TEXT,
            role_name TEXT NOT NULL,
            discovered_count INT NOT NULL DEFAULT 0,
            checked_count INT NOT NULL DEFAULT 0,
            eligible_count INT NOT NULL DEFAULT 0,
            closed_count INT NOT NULL DEFAULT 0,
            mismatched_count INT NOT NULL DEFAULT 0,
            unknown_count INT NOT NULL DEFAULT 0,
            timeout_count INT NOT NULL DEFAULT 0,
            error_count INT NOT NULL DEFAULT 0,
            duration_ms INT NOT NULL DEFAULT 0,
            created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
        );
        """
    )


def _evidence_fingerprint(obs: VacancyObservation, verdict: VacancyVerdict) -> str:
    payload = json.dumps(
        {
            "status": verdict.vacancy_status,
            "title": obs.title,
            "location": obs.allowed_locations,
            "work_mode": obs.work_mode_text,
            "apply_status": obs.apply_status,
            "closed": obs.closed_message,
            "expiry": obs.raw_expiry,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class InMemoryJobStore:
    """Deterministic transactional store mirror for offline unit tests and fallback when Postgres is disabled."""

    def __init__(self) -> None:
        self.sources: dict[str, dict] = {}
        self.vacancies: dict[str, dict] = {}
        self.outcomes: list[dict] = []

    def upsert_source(
        self,
        source_id: str,
        employer: str,
        seed_url: str,
        *,
        tenant: str | None = None,
        allowed_hosts: list[str] | tuple[str, ...] = (),
        pagination: str = "none",
        crawl_state: str = "idle",
        last_successful_scan: datetime | None = None,
        next_retry: datetime | None = None,
        failure_reason: str | None = None,
    ) -> None:
        self.sources[source_id] = {
            "source_id": source_id,
            "employer": employer,
            "seed_url": seed_url,
            "tenant": tenant,
            "allowed_hosts": list(allowed_hosts),
            "pagination": pagination,
            "crawl_state": crawl_state,
            "last_successful_scan": last_successful_scan,
            "next_retry": next_retry,
            "failure_reason": failure_reason,
        }

    def acquire_lease(self, internal_id: str, owner: str, ttl_seconds: int = 60, *, now: datetime | None = None) -> bool:
        now_dt = now or datetime.now(timezone.utc)
        row = self.vacancies.get(internal_id)
        if row is None:
            return True
        exp = row.get("lease_expires_at")
        if exp is None or exp <= now_dt or row.get("lease_owner") == owner:
            row["lease_owner"] = owner
            row["lease_expires_at"] = now_dt + timedelta(seconds=ttl_seconds)
            return True
        return False

    def release_lease(self, internal_id: str, owner: str) -> None:
        row = self.vacancies.get(internal_id)
        if row and row.get("lease_owner") == owner:
            row["lease_owner"] = None
            row["lease_expires_at"] = None

    def upsert_vacancy(self, obs: VacancyObservation, verdict: VacancyVerdict, *, now: datetime | None = None) -> dict:
        now_dt = now or datetime.now(timezone.utc)
        attempt_dt = datetime.fromisoformat(obs.retrieved_at.replace("Z", "+00:00")) if obs.retrieved_at else now_dt
        verified_dt = (
            datetime.fromisoformat(verdict.last_successful_verification.replace("Z", "+00:00"))
            if verdict.last_successful_verification
            else None
        )
        canon = canonical_url(obs.final_detail_url or obs.original_url)
        orig_canon = canonical_url(obs.original_url)
        internal_id = stable_job_id(obs)

        # Locate existing row by (source_id, external_req_id) or (source_id, canonical_url)
        existing_id = None
        for vid, row in self.vacancies.items():
            if row["source_id"] != obs.source_id:
                continue
            if obs.requisition_id and row.get("external_req_id") == obs.requisition_id:
                existing_id = vid
                break
            if row.get("canonical_url") in {canon, orig_canon} or orig_canon in row.get("url_aliases", []):
                existing_id = vid
                break

        if existing_id is not None:
            prev = self.vacancies[existing_id]
            # Prevent an older check from overwriting a newer verdict
            if prev["attempt_at"] > attempt_dt:
                return prev
            internal_id = existing_id
            aliases = list(dict.fromkeys([*prev.get("url_aliases", []), prev["canonical_url"], orig_canon]))
            aliases = [a for a in aliases if a and a != canon]
            kept_verified_at = verified_dt if verified_dt is not None else prev.get("verified_at")
        else:
            aliases = [orig_canon] if orig_canon and orig_canon != canon else []
            kept_verified_at = verified_dt

        record = {
            "internal_id": internal_id,
            "source_id": obs.source_id,
            "external_req_id": obs.requisition_id,
            "canonical_url": canon,
            "url_aliases": aliases,
            "employer": obs.employer,
            "title": obs.title,
            "normalized_fields": {
                "work_mode": obs.work_mode_text,
                "allowed_locations": obs.allowed_locations,
                "employment_type": obs.employment_type,
                "date_posted": obs.date_posted,
            },
            "status": verdict.vacancy_status,
            "last_seen": now_dt,
            "verified_at": kept_verified_at,
            "attempt_at": attempt_dt,
            "evidence_fingerprint": _evidence_fingerprint(obs, verdict),
            "evidence_excerpts": verdict.evidence,
            "needs_recheck": False,
            "lease_owner": None,
            "lease_expires_at": None,
            "observation": obs,
        }
        self.vacancies[internal_id] = record
        return record

    def mark_missing_after_scan(self, source_id: str, seen_urls: set[str], *, complete_scan: bool) -> int:
        """Absence from an incomplete crawl never proves closure; complete scans only mark for direct recheck."""
        if not complete_scan:
            return 0
        flagged = 0
        for row in self.vacancies.values():
            if row["source_id"] == source_id and row["status"] == "open" and row["canonical_url"] not in seen_urls:
                row["needs_recheck"] = True
                flagged += 1
        return flagged

    def list_source_vacancies(self, source_id: str) -> list[dict]:
        return [r for r in self.vacancies.values() if r["source_id"] == source_id]

    def record_outcome(self, thread_id: str | None, outcome: dict) -> None:
        self.outcomes.append({"thread_id": thread_id, **outcome})


class PostgresJobStore:
    """PostgreSQL-backed store using app.memory.stm.get_pool()."""

    def __init__(self, pool_provider) -> None:
        self._get_pool = pool_provider

    def upsert_source(
        self,
        source_id: str,
        employer: str,
        seed_url: str,
        *,
        tenant: str | None = None,
        allowed_hosts: list[str] | tuple[str, ...] = (),
        pagination: str = "none",
        crawl_state: str = "idle",
        last_successful_scan: datetime | None = None,
        next_retry: datetime | None = None,
        failure_reason: str | None = None,
    ) -> None:
        with self._get_pool().connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO job_sources (
                        source_id, employer, seed_url, tenant, allowed_hosts,
                        pagination, crawl_state, last_successful_scan, next_retry, failure_reason, updated_at
                    ) VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (source_id) DO UPDATE SET
                        employer = EXCLUDED.employer,
                        seed_url = EXCLUDED.seed_url,
                        tenant = EXCLUDED.tenant,
                        allowed_hosts = EXCLUDED.allowed_hosts,
                        pagination = EXCLUDED.pagination,
                        crawl_state = EXCLUDED.crawl_state,
                        last_successful_scan = COALESCE(EXCLUDED.last_successful_scan, job_sources.last_successful_scan),
                        next_retry = EXCLUDED.next_retry,
                        failure_reason = EXCLUDED.failure_reason,
                        updated_at = NOW();
                    """,
                    (
                        source_id,
                        employer,
                        seed_url,
                        tenant,
                        json.dumps(list(allowed_hosts)),
                        pagination,
                        crawl_state,
                        last_successful_scan,
                        next_retry,
                        failure_reason,
                    ),
                )

    def acquire_lease(self, internal_id: str, owner: str, ttl_seconds: int = 60) -> bool:
        with self._get_pool().connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE job_vacancies
                    SET lease_owner = %s,
                        lease_expires_at = NOW() + (%s || ' seconds')::interval
                    WHERE internal_id = %s
                      AND (lease_expires_at IS NULL OR lease_expires_at <= NOW() OR lease_owner = %s)
                    RETURNING internal_id;
                    """,
                    (owner, int(ttl_seconds), internal_id, owner),
                )
                return cur.fetchone() is not None

    def upsert_vacancy(self, obs: VacancyObservation, verdict: VacancyVerdict) -> None:
        canon = canonical_url(obs.final_detail_url or obs.original_url)
        orig_canon = canonical_url(obs.original_url)
        aliases = [orig_canon] if orig_canon and orig_canon != canon else []
        attempt_dt = (
            datetime.fromisoformat(obs.retrieved_at.replace("Z", "+00:00"))
            if obs.retrieved_at
            else datetime.now(timezone.utc)
        )
        verified_dt = (
            datetime.fromisoformat(verdict.last_successful_verification.replace("Z", "+00:00"))
            if verdict.last_successful_verification
            else None
        )
        internal_id = stable_job_id(obs)
        norm_fields = json.dumps({
            "work_mode": obs.work_mode_text,
            "allowed_locations": obs.allowed_locations,
            "employment_type": obs.employment_type,
            "date_posted": obs.date_posted,
        })
        excerpts = json.dumps(verdict.evidence)
        fp = _evidence_fingerprint(obs, verdict)

        with self._get_pool().connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO job_vacancies (
                            internal_id, source_id, external_req_id, canonical_url, url_aliases,
                            employer, title, normalized_fields, status, last_seen,
                            verified_at, attempt_at, evidence_fingerprint, evidence_excerpts, needs_recheck
                        ) VALUES (
                            %s, %s, %s, %s, %s::jsonb,
                            %s, %s, %s::jsonb, %s, NOW(),
                            %s, %s, %s, %s::jsonb, FALSE
                        )
                        ON CONFLICT (internal_id) DO UPDATE SET
                            canonical_url = EXCLUDED.canonical_url,
                            url_aliases = (
                                SELECT COALESCE(jsonb_agg(DISTINCT elem), '[]'::jsonb)
                                FROM jsonb_array_elements_text(job_vacancies.url_aliases || EXCLUDED.url_aliases) AS elem
                            ),
                            employer = COALESCE(EXCLUDED.employer, job_vacancies.employer),
                            title = COALESCE(EXCLUDED.title, job_vacancies.title),
                            normalized_fields = EXCLUDED.normalized_fields,
                            status = EXCLUDED.status,
                            last_seen = NOW(),
                            verified_at = COALESCE(EXCLUDED.verified_at, job_vacancies.verified_at),
                            attempt_at = EXCLUDED.attempt_at,
                            evidence_fingerprint = EXCLUDED.evidence_fingerprint,
                            evidence_excerpts = EXCLUDED.evidence_excerpts,
                            needs_recheck = FALSE,
                            lease_owner = NULL,
                            lease_expires_at = NULL
                        WHERE job_vacancies.attempt_at <= EXCLUDED.attempt_at;
                        """,
                        (
                            internal_id,
                            obs.source_id,
                            obs.requisition_id,
                            canon,
                            json.dumps(aliases),
                            obs.employer,
                            obs.title,
                            norm_fields,
                            verdict.vacancy_status,
                            verified_dt,
                            attempt_dt,
                            fp,
                            excerpts,
                        ),
                    )

    def record_outcome(self, thread_id: Optional[str], outcome: dict) -> None:
        with self._get_pool().connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO job_query_outcomes (
                        thread_id, role_name, discovered_count, checked_count,
                        eligible_count, closed_count, mismatched_count, unknown_count,
                        timeout_count, error_count, duration_ms
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        thread_id,
                        str(outcome.get("role", "")),
                        int(outcome.get("discovered_count", 0)),
                        int(outcome.get("checked_count", 0)),
                        int(outcome.get("eligible_count", 0)),
                        int(outcome.get("closed_count", 0)),
                        int(outcome.get("mismatched_count", 0)),
                        int(outcome.get("unknown_count", 0)),
                        int(outcome.get("timeout_count", 0)),
                        int(outcome.get("error_count", 0)),
                        int(outcome.get("duration_ms", 0)),
                    ),
                )
