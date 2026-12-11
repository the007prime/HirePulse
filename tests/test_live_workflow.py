"""Live release-gate verification tests (gated behind RUN_LIVE_TESTS=1)."""
import asyncio
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 to run live Postgres/LLM/network release gate tests",
)


def test_gate_cold_import_without_postgres():
    """Gate 1: Importing stm, ltm, pipeline must succeed even when Postgres is unreachable."""
    env = os.environ.copy()
    env["DATABASE_URL"] = "postgresql://postgres:postgres@127.0.0.1:5999/hirepulse"
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-c", "import app.memory.stm, app.memory.ltm, app.rag.pipeline; print('OK')"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout
    print(f"[Gate 1] Subprocess cold import without Postgres exited 0 in {elapsed_ms:.1f}ms")


def test_gate_tier0_router_latency():
    """Gate 2: Tier-0 local fast path executes in < 10ms with 0 network/LLM calls."""
    from langchain_core.messages import HumanMessage
    from app.agent.guardrails import (
        CAP_DOCS,
        CAP_GITHUB,
        CAP_JOBS,
        classify_turn,
        resolve_capabilities,
    )

    # Warm up regexes once
    classify_turn([HumanMessage(content="hi")])

    t0 = time.monotonic()
    res_hi = classify_turn([HumanMessage(content="Hello!")])
    elapsed_ms = (time.monotonic() - t0) * 1000
    assert res_hi == "small_talk"
    assert elapsed_ms < 10.0, f"Tier-0 took {elapsed_ms:.2f}ms"

    caps = resolve_capabilities(
        "Find remote Python jobs matching https://github.com/octocat and my resume",
        attached_files=["resume.pdf"],
    )
    assert caps == {CAP_JOBS, CAP_GITHUB, CAP_DOCS}
    print(f"[Gate 2] Tier-0 greeting latency: {elapsed_ms:.3f}ms")


def test_gate_live_github_evaluation():
    """Gate 3: Live GitHub evaluation for 'octocat' (< 1.5s cold, < 5ms cached)."""
    from app.agent.tools import web_tools

    with web_tools._GITHUB_CACHE_LOCK:
        web_tools._GITHUB_CACHE.clear()

    t0 = time.monotonic()
    cold_raw = web_tools.evaluate_github_profile.invoke({"github_url_or_username": "octocat"})
    cold_s = time.monotonic() - t0
    assert "octocat" in cold_raw.lower()

    t1 = time.monotonic()
    cached_raw = web_tools.evaluate_github_profile.invoke({"github_url_or_username": "octocat"})
    cached_ms = (time.monotonic() - t1) * 1000
    assert cached_raw == cold_raw
    print(f"[Gate 3] GitHub 'octocat' cold={cold_s:.3f}s, cached={cached_ms:.3f}ms")
    assert cold_s < 1.5, f"Cold GitHub fetch took {cold_s:.3f}s (>= 1.5s)"
    assert cached_ms < 5.0, f"Cached GitHub lookup took {cached_ms:.3f}ms (>= 5ms)"


def test_gate_small_resume_rag_inline_context():
    """Gate 4: Small-resume RAG inline context lookup completes in < 50ms."""
    from langchain_core.documents import Document
    from app.rag.pipeline import rag_system

    thread_id = f"gate-rag-{uuid.uuid4().hex[:8]}"
    sample_resume = (
        "Jane Doe - Senior Python Backend Engineer\n"
        "Skills: Python, FastAPI, PostgreSQL, Docker, LangGraph\n"
        "Experience: 5 years building low-latency distributed APIs.\n"
    )
    rag_system.ingest_documents(
        documents=[Document(page_content=sample_resume, metadata={"filename": "resume.txt"})],
        thread_id=thread_id,
    )
    try:
        t0 = time.monotonic()
        ctx = rag_system.get_small_thread_context(thread_id)
        elapsed_ms = (time.monotonic() - t0) * 1000
        assert ctx is not None and "Senior Python Backend Engineer" in ctx
        print(f"[Gate 4] Small-resume inline lookup took {elapsed_ms:.3f}ms")
        assert elapsed_ms < 50.0, f"Inline RAG lookup took {elapsed_ms:.2f}ms"
    finally:
        rag_system.delete_thread_documents(thread_id)


def test_gate_live_ats_job_search():
    """Gate 5: Live ATS-first job search returns non-empty verified postings in < 8s."""
    from app.agent.tools.web_tools import search_job_listings

    t0 = time.monotonic()
    raw = search_job_listings.invoke(
        {"roles": ["Software Engineer"], "location": "Remote"}
    )
    elapsed_s = time.monotonic() - t0
    data = json.loads(raw)
    listings = data.get("listings") or []
    print(f"[Gate 5] Live job search returned {len(listings)} verified listings in {elapsed_s:.2f}s (status={data.get('status')})")
    assert elapsed_s < 8.0, f"Live job search took {elapsed_s:.2f}s"
    assert len(listings) >= 1, f"Expected verified job listings, got: {raw[:400]}"
    assert all(str(item.get("url", "")).startswith("http") for item in listings)


def test_gate_live_sse_chat_regenerate_and_auth():
    """Gate 6-8: Live SSE /api/chat (>5 tokens, 0 ToolMessage leaks), /api/chat/regenerate (0 dupes), & auth 401/403/400."""
    from app.main import app
    from app.memory.stm import get_pool, init_db

    async def _run():
        init_db()
        created_users = []
        created_threads = []
        try:
            transport = httpx.ASGITransport(app=app)
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=60.0) as client:
                    # Gate 8a: Unauthenticated requests -> 401
                    unauth_chat = await client.post("/api/chat", json={"message": "hello"})
                    assert unauth_chat.status_code == 401
                    unauth_mem = await client.get("/api/memories")
                    assert unauth_mem.status_code == 401

                    # Signup two distinct live users
                    email1 = f"gate1-{uuid.uuid4().hex[:8]}@example.com"
                    email2 = f"gate2-{uuid.uuid4().hex[:8]}@example.com"
                    s1 = await client.post("/api/auth/signup", json={"email": email1, "password": "TestPassword123!"})
                    s2 = await client.post("/api/auth/signup", json={"email": email2, "password": "TestPassword123!"})
                    assert s1.status_code == 200, s1.text
                    assert s2.status_code == 200, s2.text
                    u1 = s1.json()
                    u2 = s2.json()
                    created_users.extend([u1["user_id"], u2["user_id"]])
                    h1 = {"Authorization": f"Bearer {u1['access_token']}"}
                    h2 = {"Authorization": f"Bearer {u2['access_token']}"}

                    # Gate 8b: Empty message -> 400/422
                    empty_resp = await client.post("/api/chat", headers=h1, json={"message": "   "})
                    assert empty_resp.status_code in (400, 422)

                    # Gate 6: Live SSE chat turn (server creates & assigns thread_id in meta event)
                    thread_id = None
                    t_start = time.monotonic()
                    ttft_s = None
                    events = []
                    async with client.stream(
                        "POST",
                        "/api/chat",
                        headers=h1,
                        json={
                            "message": "Give me 3 concrete tips to optimize a Python backend resume for ATS.",
                        },
                    ) as stream_res:
                        assert stream_res.status_code == 200
                        async for line in stream_res.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            evt = json.loads(line[6:].strip())
                            if evt.get("type") == "meta" and evt.get("thread_id") and thread_id is None:
                                thread_id = evt["thread_id"]
                                created_threads.append((thread_id, u1["user_id"]))
                            if evt.get("type") == "token" and ttft_s is None:
                                ttft_s = time.monotonic() - t_start
                            events.append(evt)
                    assert thread_id is not None

                    token_events = [e for e in events if e.get("type") == "token"]
                    full_text = "".join(e.get("content", "") for e in token_events)
                    print(f"[Gate 6] Live SSE /api/chat: tokens={len(token_events)}, TTFT={ttft_s:.3f}s, chars={len(full_text)}")
                    assert len(token_events) > 5, f"Expected > 5 streamed tokens, got {len(token_events)}"
                    assert "ToolMessage" not in full_text
                    assert any(e.get("type") == "done" for e in events)

                    # Gate 8c: Cross-user thread access -> 403
                    cross_hist = await client.get(f"/api/threads/{thread_id}/messages", headers=h2)
                    assert cross_hist.status_code == 403
                    cross_chat = await client.post(
                        "/api/chat",
                        headers=h2,
                        json={"thread_id": thread_id, "message": "Hi"},
                    )
                    assert cross_chat.status_code == 403

                    # Verify initial message count before regenerate
                    hist_before = await client.get(f"/api/threads/{thread_id}/messages", headers=h1)
                    assert hist_before.status_code == 200
                    msgs_before = hist_before.json()["messages"]
                    assert len(msgs_before) == 2

                    # Gate 7: Live regenerate (0 duplicate messages)
                    regen_events = []
                    async with client.stream(
                        "POST",
                        "/api/chat/regenerate",
                        headers=h1,
                        json={"thread_id": thread_id},
                    ) as regen_res:
                        assert regen_res.status_code == 200
                        async for line in regen_res.aiter_lines():
                            if line.startswith("data: "):
                                regen_events.append(json.loads(line[6:].strip()))

                    assert any(e.get("type") == "done" for e in regen_events)
                    hist_after = await client.get(f"/api/threads/{thread_id}/messages", headers=h1)
                    assert hist_after.status_code == 200
                    msgs_after = hist_after.json()["messages"]
                    print(f"[Gate 7] Regenerate message counts: before={len(msgs_before)}, after={len(msgs_after)}")
                    assert len(msgs_after) == 2, f"Expected 2 messages after regenerate, got {len(msgs_after)}: {msgs_after}"
                    assert msgs_after[0]["role"] in ("human", "user")
                    assert msgs_after[1]["role"] == "assistant"
        finally:
            if created_threads or created_users:
                with get_pool().connection() as conn:
                    with conn.cursor() as cur:
                        for tid, _uid in created_threads:
                            cur.execute("DELETE FROM user_threads WHERE thread_id = %s", (tid,))
                            cur.execute("DELETE FROM hidden_threads WHERE thread_id = %s", (tid,))
                            cur.execute("DELETE FROM checkpoints WHERE thread_id = %s", (tid,))
                            cur.execute("DELETE FROM checkpoint_writes WHERE thread_id = %s", (tid,))
                        for uid in created_users:
                            cur.execute("DELETE FROM users WHERE id = %s", (uid,))

    asyncio.run(_run())
