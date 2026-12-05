"""Integration tests for BrowserWorker using a local test-only HTTP fixture server."""
import asyncio
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.fixture(autouse=True, scope="module")
def _isolate_app_imports():
    before = set(sys.modules)
    yield
    for name in list(sys.modules):
        if name not in before and (name == "app" or name.startswith("app.")):
            sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def fixture_server():
    submitted: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            submitted.append(self.path)
            self.send_response(200)
            self.end_headers()

        def _send_html(self, status: int, body: str, headers: dict[str, str] | None = None):
            raw = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _send_redirect(self, location: str):
            self.send_response(302)
            self.send_header("Location", location)
            self.end_headers()

        def do_GET(self):
            if self.path == "/careers":
                self._send_html(200, "<html><body><h1>Careers at Acme AI</h1><p>Explore all roles.</p></body></html>")
                return

            if self.path == "/index-load-more":
                self._send_html(
                    200,
                    """<!doctype html><html><body>
                    <h1>Open Positions</h1>
                    <div id="list">
                      <a href="/jobs/rag-link?utm_source=board">Junior RAG Engineer</a>
                      <a href="/jobs/rag-modal">Junior RAG Engineer (Modal)</a>
                    </div>
                    <button id="more">Load more</button>
                    <script>
                      let clicks = 0;
                      document.getElementById('more').addEventListener('click', () => {
                        clicks += 1;
                        if (clicks === 1) {
                          const l = document.getElementById('list');
                          l.insertAdjacentHTML('beforeend', '<a href="/jobs/rag-iframe">Junior RAG Engineer (Iframe)</a>');
                          l.insertAdjacentHTML('beforeend', '<a href="/jobs/rag-popup">Junior RAG Engineer (Popup)</a>');
                          document.getElementById('more').style.display = 'none';
                        }
                      });
                    </script></body></html>""",
                )
                return

            if self.path == "/index-scroll":
                self._send_html(
                    200,
                    """<!doctype html><html><body style="min-height: 2200px;">
                    <h1>Open Positions</h1>
                    <div id="list"><a href="/jobs/rag-link">Junior RAG Engineer</a></div>
                    <script>
                      let loaded = false;
                      window.addEventListener('scroll', () => {
                        if (!loaded) {
                          loaded = true;
                          document.getElementById('list').insertAdjacentHTML(
                            'beforeend', '<a href="/jobs/be-1">Junior Backend Engineer</a>'
                          );
                        }
                      });
                    </script></body></html>""",
                )
                return

            if self.path.startswith("/jobs/rag-link"):
                self._send_html(
                    200,
                    """<!doctype html><html><body><main>Loading...</main><script>
                    setTimeout(() => {
                      document.querySelector('main').innerHTML = `
                        <h1>Junior RAG Engineer</h1>
                        <div itemprop="hiringOrganization">Acme AI</div>
                        <div itemprop="jobLocation">Remote - Worldwide</div>
                        <p>Requisition ID: REQ-LINK-1</p>
                        <p>Build retrieval and evaluation pipelines. We hire remotely across India.</p>
                        <a href="/go-apply-link">Apply now</a>
                      `;
                    }, 30);
                    </script></body></html>""",
                )
                return

            if self.path == "/go-apply-link":
                self._send_redirect("/apply/rag-link")
                return

            if self.path == "/apply/rag-link":
                self._send_html(
                    200,
                    """<!doctype html><html><body>
                    <h1>Apply for Junior RAG Engineer</h1>
                    <p>Requisition ID: REQ-LINK-1</p>
                    <form action="/submit" method="post">
                      <input type="text" name="email" />
                      <button type="submit">Submit application</button>
                    </form></body></html>""",
                )
                return

            if self.path == "/jobs/rag-modal":
                self._send_html(
                    200,
                    """<!doctype html><html><body>
                    <h1>Junior RAG Engineer</h1>
                    <div itemprop="hiringOrganization">Acme AI</div>
                    <div itemprop="jobLocation">Remote - India</div>
                    <p>Requisition ID: REQ-MODAL-2</p>
                    <button id="applyBtn" type="button">Apply now</button>
                    <script>
                      document.getElementById('applyBtn').addEventListener('click', () => {
                        const dlg = document.createElement('div');
                        dlg.setAttribute('role', 'dialog');
                        dlg.innerHTML = `
                          <h2>Apply for Junior RAG Engineer (REQ-MODAL-2)</h2>
                          <form action="/submit" method="post">
                            <input type="text" name="email" />
                            <button type="submit">Submit application</button>
                          </form>`;
                        document.body.appendChild(dlg);
                      });
                    </script></body></html>""",
                )
                return

            if self.path == "/jobs/rag-iframe":
                self._send_html(
                    200,
                    """<!doctype html><html><body>
                    <h1>Junior RAG Engineer</h1>
                    <div itemprop="hiringOrganization">Acme AI</div>
                    <div itemprop="jobLocation">Remote - India</div>
                    <p>Requisition ID: REQ-IFRAME-3</p>
                    <button id="applyBtn" type="button">Apply now</button>
                    <script>
                      document.getElementById('applyBtn').addEventListener('click', () => {
                        const f = document.createElement('iframe');
                        f.src = '/iframe-apply/rag-iframe';
                        document.body.appendChild(f);
                      });
                    </script></body></html>""",
                )
                return

            if self.path == "/iframe-apply/rag-iframe":
                self._send_html(
                    200,
                    """<!doctype html><html><body>
                    <h2>Junior RAG Engineer (REQ-IFRAME-3)</h2>
                    <form action="/submit" method="post">
                      <input type="text" name="email" />
                      <button type="submit">Submit application</button>
                    </form></body></html>""",
                )
                return

            if self.path == "/jobs/rag-popup":
                self._send_html(
                    200,
                    """<!doctype html><html><body>
                    <h1>Junior RAG Engineer</h1>
                    <div itemprop="hiringOrganization">Acme AI</div>
                    <div itemprop="jobLocation">Remote - India</div>
                    <p>Requisition ID: REQ-POPUP-4</p>
                    <button id="applyBtn" type="button">Apply now</button>
                    <script>
                      document.getElementById('applyBtn').addEventListener('click', () => {
                        window.open('/apply/rag-popup', '_blank');
                      });
                    </script></body></html>""",
                )
                return

            if self.path == "/apply/rag-popup":
                self._send_html(
                    200,
                    """<!doctype html><html><body>
                    <h1>Apply for Junior RAG Engineer</h1>
                    <p>Requisition ID: REQ-POPUP-4</p>
                    <form action="/submit" method="post">
                      <input type="text" name="email" />
                      <button type="submit">Submit application</button>
                    </form></body></html>""",
                )
                return

            if self.path == "/jobs/bad-apply-redirect":
                self._send_html(
                    200,
                    """<!doctype html><html><body>
                    <h1>Junior RAG Engineer</h1>
                    <div itemprop="hiringOrganization">Acme AI</div>
                    <div itemprop="jobLocation">Remote - India</div>
                    <a href="/go-careers">Apply now</a>
                    </body></html>""",
                )
                return

            if self.path == "/go-careers":
                self._send_redirect("/careers")
                return

            if self.path == "/jobs/rate-limited":
                self._send_html(429, "Rate limit exceeded", headers={"Retry-After": "30"})
                return

            if self.path == "/jobs/slow":
                time.sleep(1.5)
                self._send_html(200, "<h1>Junior RAG Engineer</h1>")
                return

            if self.path == "/jobs/be-1":
                self._send_html(
                    200,
                    """<!doctype html><html><body>
                    <h1>Junior Backend Engineer</h1>
                    <div itemprop="hiringOrganization">Acme AI</div>
                    <div itemprop="jobLocation">Remote - India</div>
                    <form action="/submit" method="post">
                      <input type="text" name="email" />
                      <button type="submit">Submit application</button>
                    </form></body></html>""",
                )
                return

            self._send_html(404, "Not found")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", submitted
    finally:
        server.shutdown()
        server.server_close()


def test_browser_worker_discovery_apply_flows_and_safety(fixture_server):
    """Exercise Load More, infinite scroll, redirect/modal/iframe/popup apply inspection, and zero submissions."""
    from app.agent.tools.browser_worker import BrowserWorker
    from app.agent.tools.job_listings import (
        build_verified_shortlist,
        parse_structured_query,
        verify_vacancy_observation,
    )

    base_url, submitted = fixture_server
    worker = BrowserWorker(allow_private_network=True, allowed_hosts={"127.0.0.1"})
    try:
        # 1. Pagination: Load more & infinite scroll
        disc_more = worker.discover_links(f"{base_url}/index-load-more", source_id="acme", pagination="load_more")
        assert disc_more.completed is True
        assert f"{base_url}/jobs/rag-link" in disc_more.discovered_urls  # utm_source stripped
        assert f"{base_url}/jobs/rag-iframe" in disc_more.discovered_urls
        assert f"{base_url}/jobs/rag-popup" in disc_more.discovered_urls

        disc_scroll = worker.discover_links(f"{base_url}/index-scroll", source_id="acme", pagination="infinite_scroll")
        assert f"{base_url}/jobs/be-1" in disc_scroll.discovered_urls

        # 2. Verify all 4 positive apply modes (redirect link, modal, iframe, popup)
        query = parse_structured_query(
            roles=["Junior RAG Engineer"],
            location="Remote India",
            seniority=["junior"],
            work_mode="remote",
        )
        observations = [
            worker.verify_vacancy(f"{base_url}{path}", source_id="acme", timeout_seconds=8.0)
            for path in ("/jobs/rag-link", "/jobs/rag-modal", "/jobs/rag-iframe", "/jobs/rag-popup")
        ]
        for obs in observations:
            assert obs.apply_status == "open", f"Failed apply inspection for {obs.original_url}: {obs}"
            verdict = verify_vacancy_observation(obs, query)
            assert verdict.publishable is True, f"Expected publishable for {obs.original_url}: {verdict}"

        shortlist = build_verified_shortlist(observations, query)
        assert len(shortlist["listings"]) == 4

        # 3. Apply redirecting to /careers is rejected
        bad_obs = worker.verify_vacancy(f"{base_url}/jobs/bad-apply-redirect", source_id="acme", timeout_seconds=8.0)
        bad_verdict = verify_vacancy_observation(bad_obs, query)
        assert bad_verdict.vacancy_status == "closed"
        assert bad_verdict.publishable is False

        # 4. 429 preserves Retry-After and yields unknown
        rl_obs = worker.verify_vacancy(f"{base_url}/jobs/rate-limited", source_id="acme", timeout_seconds=8.0)
        assert rl_obs.http_status == 429
        assert rl_obs.retry_after == "30"
        rl_verdict = verify_vacancy_observation(rl_obs, query)
        assert rl_verdict.vacancy_status == "unknown"
        assert rl_verdict.publishable is False

        # 5. Timeout closes contexts cleanly and returns unknown
        slow_obs = worker.verify_vacancy(f"{base_url}/jobs/slow", source_id="acme", timeout_seconds=0.6)
        assert slow_obs.error_category == "timeout"
        assert worker.active_contexts == 0

        # 6. Async interface works cleanly
        async_read = asyncio.run(worker.aread_page(f"{base_url}/apply/rag-link", timeout_seconds=8.0))
        assert async_read.ok is True
        assert "Junior RAG Engineer" in async_read.content

        assert submitted == []
        assert worker.active_contexts == 0
    finally:
        worker.shutdown()


def test_browser_worker_blocks_private_network_in_production_mode(fixture_server):
    """Production network policy blocks loopback/private destinations before navigation."""
    from app.agent.tools.browser_worker import BrowserWorker

    base_url, _ = fixture_server
    worker = BrowserWorker(allow_private_network=False)
    try:
        obs = worker.verify_vacancy(f"{base_url}/jobs/rag-link", source_id="prod")
        assert obs.error_category == "blocked_destination"

        meta_obs = worker.verify_vacancy("http://169.254.169.254/latest/meta-data/", source_id="prod")
        assert meta_obs.error_category == "blocked_destination"
        assert worker.active_contexts == 0
    finally:
        worker.shutdown()


def test_commit3_store_leases_aliasing_and_catalog_outage(fixture_server):
    """Verify store leases, redirect aliasing, newer-verdict preservation, incomplete-scan safety, and partial outage coverage."""
    from datetime import datetime, timedelta, timezone
    from app.agent.tools.browser_worker import BrowserWorker
    from app.agent.tools.job_listings import VacancyObservation, parse_structured_query, verify_vacancy_observation
    from app.agent.tools.source_catalog import BrowserJobDiscovery, SourceConfig
    from app.memory.job_store import InMemoryJobStore, init_job_tables

    # 1. SQL DDL helper executes cleanly against a recording cursor
    executed_sql: list[str] = []
    init_job_tables(type("Cur", (), {"execute": lambda self, sql: executed_sql.append(sql)})())
    joined = "\n".join(executed_sql)
    assert "CREATE TABLE IF NOT EXISTS job_sources" in joined
    assert "CREATE TABLE IF NOT EXISTS job_vacancies" in joined
    assert "uq_job_vacancies_source_req" in joined
    assert "uq_job_vacancies_source_url" in joined
    assert "CREATE TABLE IF NOT EXISTS job_query_outcomes" in joined

    # 2. Lease, redirect aliasing, stale-check non-overwrite, and incomplete crawl safety
    store = InMemoryJobStore()
    store.upsert_source("acme", "Acme AI", "https://careers.example/jobs")
    now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    q = parse_structured_query(["Junior RAG Engineer"], location="Remote India", seniority=["junior"], work_mode="remote")

    newer_obs = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/old-rag",
        final_detail_url="https://careers.example/jobs/rag-1",
        employer="Acme AI",
        title="Junior RAG Engineer",
        requisition_id="REQ-1",
        http_status=200,
        retrieved_at=now.isoformat(),
        apply_status="open",
        apply_identity_evidence="REQ-1",
        work_mode_text="Remote",
        allowed_locations="India",
    )
    newer_verdict = verify_vacancy_observation(newer_obs, q, now=now)
    saved = store.upsert_vacancy(newer_obs, newer_verdict, now=now)
    assert "https://careers.example/old-rag" in saved["url_aliases"]

    # Older check must NOT overwrite newer verdict
    older_obs = VacancyObservation(
        source_id="acme",
        original_url="https://careers.example/jobs/rag-1",
        final_detail_url="https://careers.example/jobs/rag-1",
        employer="Acme AI",
        title="Junior RAG Engineer",
        requisition_id="REQ-1",
        http_status=200,
        retrieved_at=(now - timedelta(minutes=5)).isoformat(),
        closed_message="Closed",
        apply_status="closed",
        work_mode_text="Remote",
        allowed_locations="India",
    )
    older_verdict = verify_vacancy_observation(older_obs, q, now=now)
    after_old = store.upsert_vacancy(older_obs, older_verdict, now=now)
    assert after_old["status"] == "open"

    # Per-vacancy lease prevents concurrent session refresh
    assert store.acquire_lease(saved["internal_id"], "session-a", ttl_seconds=60, now=now) is True
    assert store.acquire_lease(saved["internal_id"], "session-b", ttl_seconds=60, now=now) is False
    store.release_lease(saved["internal_id"], "session-a")
    assert store.acquire_lease(saved["internal_id"], "session-b", ttl_seconds=60, now=now) is True

    # Incomplete scan never closes/flags missing items; complete scan flags for direct recheck
    assert store.mark_missing_after_scan("acme", set(), complete_scan=False) == 0
    assert store.mark_missing_after_scan("acme", set(), complete_scan=True) == 1
    assert store.vacancies[saved["internal_id"]]["needs_recheck"] is True

    # 3. Catalog discovery with 1 healthy source + 1 unavailable source
    base_url, _ = fixture_server
    worker = BrowserWorker(allow_private_network=True, allowed_hosts={"127.0.0.1"})
    try:
        catalog = [
            SourceConfig(source_id="acme", employer="Acme AI", start_url=f"{base_url}/index-load-more", pagination="load_more"),
            SourceConfig(source_id="down", employer="Down Corp", start_url=f"{base_url}/does-not-exist"),
        ]
        discovery = BrowserJobDiscovery(worker, catalog)
        res = discovery.search_and_verify(q, max_candidates_per_role=4)
        assert res["status"] == "partial"
        assert "1 unavailable" in res["coverage_summary"]
        assert len(res["listings"]) >= 1
        assert all(c.get("job_id") and c.get("verified_at") for c in res["listings"])
    finally:
        worker.shutdown()


def test_commit3_sse_job_results_history_restore_and_regenerate(monkeypatch):
    """Verify SSE job_results emission, thread history card restore, preexisting threads, and regenerate replacement."""
    import importlib.util
    import json
    from pathlib import Path
    from types import ModuleType, SimpleNamespace
    from unittest.mock import Mock
    from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
    from app.memory.stm import get_thread_messages

    ROOT = Path(__file__).resolve().parents[1]

    # 1. History restore: preexisting thread (no job cards) + thread with compacted job cards
    cards_turn = [
        HumanMessage(content="Find Junior RAG Engineer jobs in India"),
        AIMessage(content="", tool_calls=[{"name": "search_job_listings", "args": {"roles": ["Junior RAG Engineer"]}, "id": "tc1"}]),
        ToolMessage(
            content=json.dumps({
                "status": "ok",
                "columns": ["job_id", "url", "title", "employer", "eligibility", "verified_at"],
                "listings": [["job-abc", "https://careers.example/jobs/rag-1", "Junior RAG Engineer", "Acme", "confirmed", "2026-12-05T10:00:00+00:00"]],
                "roles": [{"role": "Junior RAG Engineer", "outcome": "verified_matches", "verified_count": 1}],
            }),
            name="search_job_listings",
            tool_call_id="tc1",
        ),
        AIMessage(content="Found 1 verified opening."),
        HumanMessage(content="Review my resume"),
        AIMessage(content="Your resume has strong Python metrics."),
    ]
    fake_bot_state = SimpleNamespace(get_state=lambda cfg: SimpleNamespace(values={"messages": cards_turn}))
    restored = get_thread_messages(fake_bot_state, "t1")
    assert restored[1]["job_results"]["listings"][0]["job_id"] == "job-abc"
    assert restored[1]["job_results"]["listings"][0]["verified_at"] == "2026-12-05T10:00:00+00:00"
    assert "job_results" not in restored[3]  # preexisting / non-job turn renders normally

    # 2. SSE chat & regenerate emit structured job_results before done (and omit for non-job turns)
    card_payload = {
        "status": "ok",
        "listings": [
            {
                "job_id": "job-xyz",
                "url": "https://careers.example/jobs/rag-1",
                "title": "Junior RAG Engineer",
                "employer": "Acme",
                "eligibility": "confirmed",
                "verified_at": "2026-12-05T11:00:00+00:00",
            }
        ],
        "roles": [{"role": "Junior RAG Engineer", "outcome": "verified_matches", "verified_count": 1}],
    }

    async def fake_astream_jobs(payload, config=None, stream_mode=None):
        yield ("updates", {"tools": {"messages": [ToolMessage(content=json.dumps(card_payload), name="search_job_listings", tool_call_id="tc1")]}})
        yield ("messages", (AIMessageChunk(content="Verified opening found."), {"langgraph_node": "Chatnode"}))

    async def fake_astream_regen(payload, config=None, stream_mode=None):
        yield ("updates", {"tools": {"messages": [ToolMessage(content=json.dumps({**card_payload, "listings": [{**card_payload["listings"][0], "job_id": "job-regen"}]}), name="search_job_listings", tool_call_id="tc2")]}})
        yield ("messages", (AIMessageChunk(content="Refreshed opening found."), {"langgraph_node": "Chatnode"}))

    fake_chatbot = SimpleNamespace(
        checkpointer=None,
        astream=fake_astream_jobs,
        get_state=Mock(return_value=SimpleNamespace(values={"messages": []})),
    )

    agent_pkg = ModuleType("app.agent")
    agent_pkg.__path__ = [str(ROOT / "app/agent")]
    monkeypatch.setitem(sys.modules, "app.agent", agent_pkg)
    api_pkg = ModuleType("app.api")
    api_pkg.__path__ = [str(ROOT / "app/api")]
    schemas_pkg = ModuleType("app.api.schemas")
    schemas_pkg.__path__ = [str(ROOT / "app/api/schemas")]
    monkeypatch.setitem(sys.modules, "app.api", api_pkg)
    monkeypatch.setitem(sys.modules, "app.api.schemas", schemas_pkg)
    monkeypatch.setitem(sys.modules, "app.agent.graph", SimpleNamespace(chatbot=fake_chatbot, maybe_update_thread_summary=Mock()))
    monkeypatch.setitem(
        sys.modules,
        "app.memory.stm",
        SimpleNamespace(
            is_thread_owner=Mock(return_value=True),
            register_user_thread=Mock(),
            find_parent_checkpoint_for_turn=Mock(return_value=({"configurable": {"checkpoint_id": "p1"}}, "Find jobs")),
        ),
    )
    monkeypatch.setitem(sys.modules, "app.rag.pipeline", SimpleNamespace(rag_system=SimpleNamespace(get_thread_files=Mock(return_value=[]))))
    monkeypatch.setitem(sys.modules, "app.auth.security", SimpleNamespace(get_current_user=Mock()))

    spec = importlib.util.spec_from_file_location("test_commit3_chat_mod", ROOT / "app/api/routes/chat.py")
    chat_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat_mod)
    monkeypatch.setattr(chat_mod, "classify_turn", lambda msgs, attached_files=(): "career")

    async def _collect_chat():
        resp = await chat_mod.chat_stream(chat_mod.ChatRequest(message="Find jobs"), current_user={"id": "u1"})
        return [json.loads(frame.removeprefix("data: ")) async for frame in resp.body_iterator]

    events = asyncio.run(_collect_chat())
    types = [e["type"] for e in events]
    assert "job_results" in types
    assert types.index("job_results") < types.index("done")
    job_evt = next(e for e in events if e["type"] == "job_results")
    assert job_evt["listings"][0]["job_id"] == "job-xyz"

    fake_chatbot.astream = fake_astream_regen

    async def _collect_regen():
        resp = await chat_mod.regenerate_stream(chat_mod.RegenerateRequest(thread_id="t1", message_index=1), current_user={"id": "u1"})
        return [json.loads(frame.removeprefix("data: ")) async for frame in resp.body_iterator]

    regen_events = asyncio.run(_collect_regen())
    regen_job_evt = next(e for e in regen_events if e["type"] == "job_results")
    assert regen_job_evt["listings"][0]["job_id"] == "job-regen"


def test_commit4_zero_provider_calls_across_all_browsing_entrypoints(fixture_server, monkeypatch):
    """Ensure all browsing entry points run via local BrowserWorker with zero hosted search/reader calls."""
    import json
    import httpx
    from unittest.mock import Mock
    from app.agent.tools import scraper, web_tools
    from app.agent.tools.browser_worker import BrowserWorker

    base_url, _ = fixture_server

    # Unset all legacy browsing/ATS env keys
    for key in (
        "FIRECRAWL_API_KEY",
        "TAVILY_API_KEY",
        "JINA_API_KEY",
        "ENABLE_JINA_FALLBACK",
        "GREENHOUSE_BOARD_TOKENS",
        "LEVER_BOARD_TOKENS",
        "ASHBY_BOARD_TOKENS",
    ):
        monkeypatch.delenv(key, raising=False)

    # Make any legacy httpx Client creation fail immediately during browsing calls
    monkeypatch.setattr(httpx, "Client", Mock(side_effect=AssertionError("Hosted HTTP client must not be invoked")))
    monkeypatch.setattr(httpx, "AsyncClient", Mock(side_effect=AssertionError("Hosted AsyncClient must not be invoked")))

    worker = BrowserWorker(allow_private_network=True, allowed_hosts={"127.0.0.1"})
    scraper.set_browser_worker(worker)
    # Allow test-only local fixture server past public IP preflight
    monkeypatch.setattr(scraper, "validate_public_url", lambda u: (u.startswith(base_url), u))
    monkeypatch.setenv(
        "JOB_SOURCES_JSON",
        json.dumps([{"source_id": "acme", "employer": "Acme AI", "start_url": f"{base_url}/index-load-more", "pagination": "load_more"}]),
    )
    monkeypatch.setenv(
        "NEWS_SOURCES_JSON",
        json.dumps([{"url": f"{base_url}/careers", "title": "Acme AI Hiring News"}]),
    )

    try:
        # 1. Job search
        job_res = json.loads(
            web_tools.search_job_listings.invoke(
                {"roles": ["Junior RAG Engineer"], "location": "Remote India", "seniority": "junior", "work_mode": "remote"}
            )
        )
        assert job_res["status"] == "ok"
        assert len(job_res["listings"]) >= 1

        # 2. Career news search
        news_res = web_tools.search_latest_news.invoke({"query": "Acme AI hiring"})
        assert "Acme AI" in news_res
        assert "browser_worker" in news_res

        # 3. Single webpage browse
        browse_res = web_tools.browse_webpage.invoke({"url": f"{base_url}/careers", "purpose": "Read company career page"})
        assert "Careers at Acme AI" in browse_res
        assert "browser_worker" in browse_res

        # 4. Batch web content scrape
        scrape_res = web_tools.scrape_web_content.invoke({"query": f"Review hiring details at {base_url}/careers"})
        assert "Careers at Acme AI" in scrape_res

        # 5. Direct scraper.scrape_url & scraper.scrape_urls
        direct_one = scraper.scrape_url(f"{base_url}/apply/rag-link")
        assert direct_one.ok and direct_one.method == "browser_worker"
        direct_many = scraper.scrape_urls([f"{base_url}/apply/rag-link", f"{base_url}/careers"])
        assert len(direct_many) == 2 and all(r.ok and r.method == "browser_worker" for r in direct_many)
    finally:
        scraper.set_browser_worker(None)
        worker.shutdown()
