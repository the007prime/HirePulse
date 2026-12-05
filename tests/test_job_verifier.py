"""Core verifier regression tests and local Playwright JavaScript fixture."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.fixture(autouse=True, scope="module")
def _isolate_app_imports():
    """Avoid leaving app.* modules cached in sys.modules for downstream mock-based tests."""
    before = set(sys.modules)
    yield
    for name in list(sys.modules):
        if name not in before and (name == "app" or name.startswith("app.")):
            sys.modules.pop(name, None)


def _serve_single_vacancy(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def test_remote_india_contradiction_and_confirmation(monkeypatch):
    """'Remote Worldwide' + US residency restriction must exclude Remote India; explicit India remote confirms with excerpt."""
    from app.agent.tools import scraper, web_tools
    from app.agent.tools.browser_worker import BrowserWorker
    from app.agent.tools.job_listings import make_listing

    contradiction_desc = "Build retrieval pipelines. Applicants must reside in the United States."
    confirmed_desc = "Build retrieval pipelines. We hire remotely across India."

    # 1. Direct make_listing check
    assert make_listing(
        "https://careers.example/jobs/rag-1",
        "Junior RAG Engineer",
        "Acme",
        ["Junior RAG Engineer"],
        "Remote India",
        "Remote Worldwide",
        contradiction_desc,
    ) is None

    confirmed_direct = make_listing(
        "https://careers.example/jobs/rag-1",
        "Junior RAG Engineer",
        "Acme",
        ["Junior RAG Engineer"],
        "Remote India",
        "Remote Worldwide",
        confirmed_desc,
    )
    assert confirmed_direct is not None
    assert confirmed_direct["eligibility"] == "confirmed"
    assert "we hire remotely across india" in (confirmed_direct.get("evidence") or "").casefold()

    # 2. Public tool (search_job_listings) check via BrowserWorker
    state = {"desc": contradiction_desc}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/careers-index":
                body = '<html><body><h1>Jobs</h1><a href="/jobs/rag-1">Junior RAG Engineer</a></body></html>'
            elif self.path == "/jobs/rag-1":
                posting = {
                    "@type": "JobPosting",
                    "title": "Junior RAG Engineer",
                    "hiringOrganization": {"name": "Acme"},
                    "jobLocationType": "TELECOMMUTE",
                    "applicantLocationRequirements": {"@type": "Country", "name": "Worldwide"},
                    "description": state["desc"],
                }
                body = (
                    f'<script type="application/ld+json">{json.dumps(posting)}</script>'
                    '<main><h1>Junior RAG Engineer</h1><a href="/apply/rag-1">Apply now</a></main>'
                )
            elif self.path == "/apply/rag-1":
                body = "<h1>Apply: Junior RAG Engineer</h1><form><input name='email'><button type='submit'>Submit</button></form>"
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server, base_url = _serve_single_vacancy(Handler)
    worker = BrowserWorker(allow_private_network=True, allowed_hosts={"127.0.0.1"})
    scraper.set_browser_worker(worker)
    monkeypatch.setenv(
        "JOB_SOURCES_JSON",
        json.dumps([{"source_id": "acme", "employer": "Acme", "start_url": f"{base_url}/careers-index"}]),
    )
    try:
        contradiction_res = json.loads(
            web_tools.search_job_listings.invoke(
                {"roles": ["Junior RAG Engineer"], "location": "Remote India", "seniority": "junior", "work_mode": "remote"}
            )
        )
        assert [row for row in contradiction_res["listings"] if row.get("eligibility") == "confirmed"] == []
        assert contradiction_res["listings"] == []

        state["desc"] = confirmed_desc
        confirmed_res = json.loads(
            web_tools.search_job_listings.invoke(
                {"roles": ["Junior RAG Engineer"], "location": "Remote India", "seniority": "junior", "work_mode": "remote"}
            )
        )
        assert len(confirmed_res["listings"]) == 1
        row = confirmed_res["listings"][0]
        assert row["url"] == f"{base_url}/jobs/rag-1"
        assert row["eligibility"] == "confirmed"
        assert "we hire remotely across india" in (row.get("evidence", {}).get("location") or "").casefold()
    finally:
        scraper.set_browser_worker(None)
        worker.shutdown()
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "case_name,detail_redirect,detail_html,apply_redirect,apply_html,expected_count",
    [
        (
            "visible_closure_overrides_stale_jsonld_and_apply",
            None,
            (
                '<script type="application/ld+json">'
                '{"@type":"JobPosting","title":"Junior RAG Engineer","hiringOrganization":{"name":"Acme"},'
                '"jobLocationType":"TELECOMMUTE","applicantLocationRequirements":{"name":"India"},'
                '"description":"We hire remotely across India."}</script>'
                "<main><h1>Junior RAG Engineer</h1><p>This position is no longer accepting applications.</p>"
                '<a href="/apply/rag-1">Apply now</a></main>'
            ),
            None,
            "<h1>Apply: Junior RAG Engineer</h1><form><input name='email'><button type='submit'>Submit</button></form>",
            0,
        ),
        (
            "apply_link_points_to_generic_careers_homepage",
            None,
            (
                '<main><h1>Junior RAG Engineer</h1>'
                '<span itemprop="hiringOrganization">Acme</span>'
                '<span itemprop="jobLocation">Remote - India</span>'
                '<a href="/careers">Apply now</a></main>'
            ),
            None,
            "<h1>Careers at Acme</h1><p>Join our talent community.</p>",
            0,
        ),
        (
            "apply_destination_redirects_to_careers_homepage",
            None,
            (
                '<main><h1>Junior RAG Engineer</h1>'
                '<span itemprop="hiringOrganization">Acme</span>'
                '<span itemprop="jobLocation">Remote - India</span>'
                '<a href="/apply/rag-1">Apply now</a></main>'
            ),
            "/careers",
            "<h1>Careers at Acme</h1><p>Explore all open roles.</p>",
            0,
        ),
        (
            "apply_destination_opens_another_vacancy",
            None,
            (
                '<main><h1>Junior RAG Engineer</h1>'
                '<span itemprop="hiringOrganization">Acme</span>'
                '<span itemprop="jobLocation">Remote - India</span>'
                '<a href="/jobs/999-senior-sales">Apply now</a></main>'
            ),
            None,
            "<h1>Enterprise Sales Director</h1><form><input name='email'><button type='submit'>Submit</button></form>",
            0,
        ),
        (
            "apply_destination_page_shows_expired",
            None,
            (
                '<main><h1>Junior RAG Engineer</h1>'
                '<span itemprop="hiringOrganization">Acme</span>'
                '<span itemprop="jobLocation">Remote - India</span>'
                '<a href="/apply/rag-1">Apply now</a></main>'
            ),
            None,
            "<h1>Junior RAG Engineer</h1><p>Sorry, this job posting has expired.</p>",
            0,
        ),
        (
            "detail_url_redirects_to_careers_index",
            "/careers",
            "<h1>Careers</h1>",
            None,
            "<h1>Careers</h1>",
            0,
        ),
        (
            "valid_open_posting_with_matching_apply_destination",
            None,
            (
                '<main><h1>Junior RAG Engineer</h1>'
                '<span itemprop="hiringOrganization">Acme</span>'
                '<span itemprop="jobLocation">Remote - India</span>'
                '<a href="/apply/rag-1">Apply now</a></main>'
            ),
            None,
            "<h1>Apply for Junior RAG Engineer</h1><form><input name='email'><button type='submit'>Submit</button></form>",
            1,
        ),
    ],
)
def test_expired_and_bad_application_destination_excluded(
    monkeypatch, case_name, detail_redirect, detail_html, apply_redirect, apply_html, expected_count
):
    """Closed postings, index redirects, and dead/mismatched application destinations must yield zero jobs."""
    from app.agent.tools import scraper, web_tools
    from app.agent.tools.browser_worker import BrowserWorker

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, status: int, body: str):
            raw = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/careers-index":
                self._send(200, '<html><body><a href="/jobs/rag-1">Junior RAG Engineer</a></body></html>')
            elif self.path == "/jobs/rag-1":
                if detail_redirect:
                    self.send_response(302)
                    self.send_header("Location", detail_redirect)
                    self.end_headers()
                else:
                    self._send(200, detail_html)
            elif self.path == "/apply/rag-1":
                if apply_redirect:
                    self.send_response(302)
                    self.send_header("Location", apply_redirect)
                    self.end_headers()
                else:
                    self._send(200, apply_html)
            elif self.path == "/jobs/999-senior-sales":
                self._send(200, apply_html)
            elif self.path == "/careers":
                self._send(200, "<h1>Careers at Acme</h1><p>Join our talent community.</p>")
            else:
                self._send(404, "Not found")

    server, base_url = _serve_single_vacancy(Handler)
    worker = BrowserWorker(allow_private_network=True, allowed_hosts={"127.0.0.1"})
    scraper.set_browser_worker(worker)
    monkeypatch.setenv(
        "JOB_SOURCES_JSON",
        json.dumps([{"source_id": "acme", "employer": "Acme", "start_url": f"{base_url}/careers-index"}]),
    )
    try:
        res = json.loads(
            web_tools.search_job_listings.invoke(
                {"roles": ["Junior RAG Engineer"], "location": "Remote India", "seniority": "junior", "work_mode": "remote"}
            )
        )
        assert len(res["listings"]) == expected_count, f"Unexpected result for {case_name}: {res['listings']}"
    finally:
        scraper.set_browser_worker(None)
        worker.shutdown()
        server.shutdown()
        server.server_close()


def test_positive_javascript_hydration_fixture(monkeypatch):
    """Playwright renders delayed JS vacancy + verifies open application page without submitting."""
    from app.agent.tools import scraper, web_tools
    from app.agent.tools.browser_worker import BrowserWorker

    submitted = []

    class FixtureHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            submitted.append(self.path)
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            if self.path == "/careers-index":
                html = '<!doctype html><html><body><h1>Openings</h1><a href="/jobs/rag-1">Junior RAG Engineer</a></body></html>'
            elif self.path == "/jobs/rag-1":
                html = """<!doctype html>
<html>
<head><title>Acme AI Careers</title></head>
<body>
<main>Loading vacancy...</main>
<script>
setTimeout(() => {
  document.querySelector("main").innerHTML = `
    <h1>Junior RAG Engineer</h1>
    <div itemprop="hiringOrganization">Acme AI</div>
    <div itemprop="jobLocation">Remote - Worldwide</div>
    <p>Requisition ID: REQ-2026-42</p>
    <p>Build retrieval and evaluation pipelines. We hire remotely across India.</p>
    <a href="/apply/rag-1">Apply now</a>
  `;
}, 50);
</script>
</body>
</html>"""
            elif self.path == "/apply/rag-1":
                html = """<!doctype html>
<html>
<body>
<main>Loading form...</main>
<script>
setTimeout(() => {
  document.querySelector("main").innerHTML = `
    <h1>Apply for Junior RAG Engineer</h1>
    <p>Requisition ID: REQ-2026-42</p>
    <form action="/submit" method="post">
      <input type="text" name="name" />
      <button type="submit">Submit application</button>
    </form>
  `;
}, 30);
</script>
</body>
</html>"""
            else:
                self.send_response(404)
                self.end_headers()
                return

            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server, base_url = _serve_single_vacancy(FixtureHandler)
    worker = BrowserWorker(allow_private_network=True, allowed_hosts={"127.0.0.1"})
    scraper.set_browser_worker(worker)
    monkeypatch.setenv(
        "JOB_SOURCES_JSON",
        json.dumps([{"source_id": "acme-ai", "employer": "Acme AI", "start_url": f"{base_url}/careers-index"}]),
    )

    try:
        res = json.loads(
            web_tools.search_job_listings.invoke(
                {"roles": ["Junior RAG Engineer"], "location": "Remote India", "seniority": "junior", "work_mode": "remote"}
            )
        )
        assert len(res["listings"]) == 1
        row = res["listings"][0]
        assert row["url"] == f"{base_url}/jobs/rag-1"
        assert row["title"] == "Junior RAG Engineer"
        assert row["employer"] == "Acme AI"
        assert row["eligibility"] == "confirmed"
        assert row.get("verified_at")
        assert "we hire remotely across india" in (row.get("evidence", {}).get("location") or "").casefold()
        assert submitted == []
    finally:
        scraper.set_browser_worker(None)
        worker.shutdown()
        server.shutdown()
        server.server_close()


def test_commit1_verifier_decision_matrix():
    """Verify all Commit 1 observation/verdict rules (Section 11 fixture table)."""
    from datetime import datetime, timedelta, timezone
    from app.agent.tools.job_listings import (
        VacancyObservation,
        build_verified_shortlist,
        evaluate_expiry,
        parse_structured_query,
        verify_vacancy_observation,
    )

    now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    query = parse_structured_query(
        roles=["RAG Engineer"],
        location="Remote India",
        seniority=["junior"],
        work_mode="remote",
    )

    # 1. Old date posted, valid and open application -> can qualify
    old_open = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-1",
        final_detail_url="https://careers.example/jobs/rag-1",
        employer="Acme",
        title="Junior RAG Engineer",
        requisition_id="REQ-1",
        http_status=200,
        retrieved_at=now.isoformat(),
        date_posted="2025-01-15",
        apply_destination="https://careers.example/apply/rag-1",
        apply_final_url="https://careers.example/apply/rag-1",
        apply_identity_evidence="Junior RAG Engineer (REQ-1)",
        apply_status="open",
        work_mode_text="Remote",
        allowed_locations="India",
        responsibilities="Build RAG pipelines and retrieval evaluation.",
        experience_requirements="0-2 years experience.",
    )
    v_old_open = verify_vacancy_observation(old_open, query, now=now)
    assert v_old_open.vacancy_status == "open"
    assert v_old_open.publishable is True

    # 2. HTTP 200, active-looking button, past expiry or visible closure -> closed, zero published
    past_expiry = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-2",
        final_detail_url="https://careers.example/jobs/rag-2",
        title="Junior RAG Engineer",
        http_status=200,
        retrieved_at=now.isoformat(),
        raw_expiry="2026-12-01T00:00:00+00:00",
        apply_status="open",
        apply_identity_evidence="Junior RAG Engineer",
        work_mode_text="Remote",
        allowed_locations="India",
    )
    v_past = verify_vacancy_observation(past_expiry, query, now=now)
    assert v_past.vacancy_status == "closed"
    assert v_past.publishable is False

    assert evaluate_expiry("2026-12-05T17:00:00+05:30", now) == "closed"
    assert evaluate_expiry("2026-12-05T18:00:00+05:30", now) == "open"
    assert evaluate_expiry("2026-12-05", now) == "ambiguous"
    assert evaluate_expiry("2026-12-05", now, source_timezone="Asia/Kolkata") == "open"

    # 3. No expiry, visible button, application unavailable -> unknown, not published
    apply_unavail = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-3",
        final_detail_url="https://careers.example/jobs/rag-3",
        title="Junior RAG Engineer",
        http_status=200,
        retrieved_at=now.isoformat(),
        raw_expiry=None,
        apply_status="unavailable",
        work_mode_text="Remote",
        allowed_locations="India",
    )
    v_unavail = verify_vacancy_observation(apply_unavail, query, now=now)
    assert v_unavail.vacancy_status == "unknown"
    assert v_unavail.publishable is False

    # 4. "Remote" alone vs "India, hybrid" vs senior-only requirements vs missing seniority
    bare_remote = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-4",
        final_detail_url="https://careers.example/jobs/rag-4",
        title="Junior RAG Engineer",
        http_status=200,
        retrieved_at=now.isoformat(),
        apply_status="open",
        apply_identity_evidence="Junior RAG Engineer",
        work_mode_text="Remote",
        allowed_locations="",
    )
    v_bare = verify_vacancy_observation(bare_remote, query, now=now)
    assert v_bare.location_verdict == "unknown"
    assert v_bare.publishable is False

    hybrid_india = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-5",
        final_detail_url="https://careers.example/jobs/rag-5",
        title="Junior RAG Engineer",
        http_status=200,
        retrieved_at=now.isoformat(),
        apply_status="open",
        apply_identity_evidence="Junior RAG Engineer",
        work_mode_text="Hybrid",
        allowed_locations="India",
    )
    v_hybrid = verify_vacancy_observation(hybrid_india, query, now=now)
    assert v_hybrid.location_verdict == "mismatch"
    assert v_hybrid.publishable is False

    senior_req = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-6",
        final_detail_url="https://careers.example/jobs/rag-6",
        title="RAG Engineer",
        http_status=200,
        retrieved_at=now.isoformat(),
        apply_status="open",
        apply_identity_evidence="RAG Engineer",
        work_mode_text="Remote",
        allowed_locations="India",
        experience_requirements="5+ years of production Python required.",
    )
    v_senior = verify_vacancy_observation(senior_req, query, now=now)
    assert v_senior.seniority_verdict == "mismatch"
    assert v_senior.publishable is False

    missing_seniority = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-7",
        final_detail_url="https://careers.example/jobs/rag-7",
        title="RAG Engineer",
        http_status=200,
        retrieved_at=now.isoformat(),
        apply_status="open",
        apply_identity_evidence="RAG Engineer",
        work_mode_text="Remote",
        allowed_locations="India",
        experience_requirements="",
    )
    v_missing_sen = verify_vacancy_observation(missing_seniority, query, now=now)
    assert v_missing_sen.seniority_verdict == "unknown"
    assert v_missing_sen.publishable is False

    # 5. Engineering role with RAG duties vs Sales role mentioning RAG
    related_eng = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-8",
        final_detail_url="https://careers.example/jobs/rag-8",
        title="Junior AI Application Engineer",
        http_status=200,
        retrieved_at=now.isoformat(),
        apply_status="open",
        apply_identity_evidence="Junior AI Application Engineer",
        work_mode_text="Remote",
        allowed_locations="India",
        responsibilities="Design vector indexing, embeddings, and RAG evaluation suites.",
    )
    v_rel = verify_vacancy_observation(related_eng, query, now=now)
    assert v_rel.role_verdict == "match"
    assert v_rel.match_rank == "related"
    assert v_rel.publishable is True

    sales_rag = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-9",
        final_detail_url="https://careers.example/jobs/rag-9",
        title="Junior RAG Sales Engineer",
        http_status=200,
        retrieved_at=now.isoformat(),
        apply_status="open",
        apply_identity_evidence="Junior RAG Sales Engineer",
        work_mode_text="Remote",
        allowed_locations="India",
        responsibilities="Sell enterprise RAG platform subscriptions.",
    )
    v_sales = verify_vacancy_observation(sales_rag, query, now=now)
    assert v_sales.role_verdict == "mismatch"
    assert v_sales.publishable is False

    # 6. Freshness expiry + timeout on recheck -> zero confirmed, retry scheduled
    stale_ok = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-10",
        final_detail_url="https://careers.example/jobs/rag-10",
        title="Junior RAG Engineer",
        http_status=200,
        retrieved_at=(now - timedelta(minutes=20)).isoformat(),
        apply_status="open",
        apply_identity_evidence="Junior RAG Engineer",
        work_mode_text="Remote",
        allowed_locations="India",
    )
    timed_out_recheck = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-10",
        final_detail_url="https://careers.example/jobs/rag-10",
        title="Junior RAG Engineer",
        retrieved_at=now.isoformat(),
        error_category="timeout",
    )
    stale_only_res = build_verified_shortlist([stale_ok], query, now=now, freshness_seconds=900)
    assert stale_only_res["listings"] == []
    assert stale_only_res["retry_candidates"] == ["https://careers.example/jobs/rag-10"]

    recheck_fail_res = build_verified_shortlist([stale_ok, timed_out_recheck], query, now=now)
    assert recheck_fail_res["listings"] == []
    assert recheck_fail_res["status"] in {"partial", "sources_unavailable"}

    # 7. Deduplication: duplicate URLs, same title with different requisitions, newest verdict retained
    dup_old = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-1?utm_source=x",
        final_detail_url="https://careers.example/jobs/rag-1",
        employer="Acme",
        title="Junior RAG Engineer",
        requisition_id="REQ-1",
        http_status=200,
        retrieved_at=(now - timedelta(minutes=2)).isoformat(),
        apply_status="open",
        apply_identity_evidence="REQ-1",
        work_mode_text="Remote",
        allowed_locations="India",
    )
    dup_new_closed = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-1",
        final_detail_url="https://careers.example/jobs/rag-1",
        employer="Acme",
        title="Junior RAG Engineer",
        requisition_id="REQ-1",
        http_status=200,
        retrieved_at=now.isoformat(),
        closed_message="This requisition is now closed.",
        apply_status="closed",
        work_mode_text="Remote",
        allowed_locations="India",
    )
    second_req_same_title = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-1b",
        final_detail_url="https://careers.example/jobs/rag-1b",
        employer="Acme",
        title="Junior RAG Engineer",
        requisition_id="REQ-2",
        http_status=200,
        retrieved_at=now.isoformat(),
        apply_status="open",
        apply_identity_evidence="REQ-2",
        work_mode_text="Remote",
        allowed_locations="India",
    )
    dedup_res = build_verified_shortlist([dup_old, dup_new_closed, second_req_same_title], query, now=now)
    assert [c["requisition_id"] for c in dedup_res["listings"]] == ["REQ-2"]

    # 8. Two roles: both get shortlist slots even if role 1 has many matches
    two_role_query = parse_structured_query(
        roles=["RAG Engineer", "Backend Engineer"],
        location="Remote India",
        seniority=["junior"],
        work_mode="remote",
    )
    many_obs = [
        VacancyObservation(
            source_id="acme",
            original_url=f"https://careers.example/jobs/rag-{i}",
            final_detail_url=f"https://careers.example/jobs/rag-{i}",
            employer="Acme",
            title="Junior RAG Engineer",
            requisition_id=f"REQ-R-{i}",
            http_status=200,
            retrieved_at=now.isoformat(),
            apply_status="open",
            apply_identity_evidence=f"REQ-R-{i}",
            work_mode_text="Remote",
            allowed_locations="India",
        )
        for i in range(6)
    ] + [
        VacancyObservation(
            source_id="acme",
            original_url="https://careers.example/jobs/be-1",
            final_detail_url="https://careers.example/jobs/be-1",
            employer="Acme",
            title="Junior Backend Engineer",
            requisition_id="REQ-B-1",
            http_status=200,
            retrieved_at=now.isoformat(),
            apply_status="open",
            apply_identity_evidence="REQ-B-1",
            work_mode_text="Remote",
            allowed_locations="India",
        )
    ]
    two_role_res = build_verified_shortlist(many_obs, two_role_query, now=now, per_role_limit=3)
    assert {r["role"]: r["verified_count"] for r in two_role_res["roles"]} == {
        "RAG Engineer": 3,
        "Backend Engineer": 1,
    }
