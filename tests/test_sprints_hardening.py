"""Sprint A-D hardening unit and async concurrency tests."""
import asyncio
import json
import os
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

ROOT = Path(__file__).resolve().parents[1]


def test_sprint_a_lazy_import_survives_unreachable_postgres():
    """Sprint A: importing stm, ltm, pipeline must not dial Postgres or load Chroma eagerly."""
    env = os.environ.copy()
    env["DATABASE_URL"] = "postgresql://postgres:postgres@127.0.0.1:5999/hirepulse"
    code = (
        "import app.memory.stm, app.memory.ltm, app.rag.pipeline; "
        "ltm = app.memory.ltm.ltm_store; "
        "assert ltm._vectorstore is None; "
        "print('LAZY_IMPORT_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "LAZY_IMPORT_OK" in proc.stdout


def test_sprint_a_lifespan_calls_init_db_and_close_pool(monkeypatch):
    """Sprint A: FastAPI lifespan calls init_db() on startup and close_pool() on shutdown."""
    from app import main as main_mod

    called = {"init": 0, "close": 0}
    monkeypatch.setattr(main_mod, "init_db", lambda: called.__setitem__("init", called["init"] + 1))
    monkeypatch.setattr(main_mod, "close_pool", lambda: called.__setitem__("close", called["close"] + 1))

    async def _run():
        async with main_mod.lifespan(main_mod.app):
            assert called["init"] == 1
            assert called["close"] == 0
        assert called["close"] == 1

    asyncio.run(_run())


def test_sprint_b_concurrent_sse_streams_do_not_block_and_cancel_cleanly(monkeypatch):
    """Sprint B: two slow SSE streams run concurrently (~1x sleep, not 2x) and cancellation exits cleanly."""
    from app.api.routes import chat as chat_mod
    from app.auth.security import get_current_user
    from app.main import app

    @asynccontextmanager
    async def _noop_lifespan(_app):
        yield

    monkeypatch.setattr(app.router, "lifespan_context", _noop_lifespan)
    monkeypatch.setattr(chat_mod, "register_user_thread", lambda *a, **kw: None)
    monkeypatch.setattr(chat_mod, "is_thread_owner", lambda *a, **kw: True)
    monkeypatch.setattr(chat_mod, "maybe_update_thread_summary", lambda *a, **kw: None)
    monkeypatch.setattr(chat_mod.rag_system, "get_thread_files", lambda *a, **kw: [])
    monkeypatch.setattr(chat_mod.chatbot, "get_state", lambda *a, **kw: SimpleNamespace(values={"messages": []}))
    monkeypatch.setattr(
        chat_mod,
        "classify_turn",
        lambda msgs, attached_files=(): "career",
    )

    async def fake_astream(state, config=None, stream_mode=None):
        await asyncio.sleep(0.18)
        yield ("messages", (AIMessageChunk(content="Hello "), {"langgraph_node": "Chatnode"}))
        await asyncio.sleep(0.05)
        yield ("messages", (AIMessageChunk(content="world"), {"langgraph_node": "Chatnode"}))

    monkeypatch.setattr(chat_mod.chatbot, "astream", fake_astream)
    app.dependency_overrides[get_current_user] = lambda: {"id": "u1", "email": "u1@example.com"}

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            t0 = time.monotonic()
            r1, r2 = await asyncio.gather(
                client.post("/api/chat", json={"thread_id": "t1", "message": "How do I prepare for backend interviews?"}),
                client.post("/api/chat", json={"thread_id": "t2", "message": "How should I structure my projects?"}),
            )
            elapsed = time.monotonic() - t0
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert "Hello " in r1.text and "world" in r2.text
            # Sequential execution of two 0.23s streams would take >= 0.46s
            assert elapsed < 0.40, f"Streams serialized instead of running concurrently ({elapsed:.3f}s)"

        # CancelledError exits _stream_graph_turn cleanly without raising
        async def _cancelled_iter(*args, **kwargs):
            yield ("messages", (AIMessageChunk(content="partial"), {"langgraph_node": "Chatnode"}))
            raise asyncio.CancelledError()

        monkeypatch.setattr(chat_mod, "_iter_graph_events", _cancelled_iter)
        events = []
        async for evt in chat_mod._stream_graph_turn(HumanMessage(content="test"), {"configurable": {"thread_id": "t1", "user_id": "u1"}}, "t1"):
            events.append(evt)
        assert len(events) >= 1
        assert not any('"error"' in e for e in events)

    try:
        asyncio.run(_run())
    finally:
        app.dependency_overrides.clear()


def test_sprint_c_multi_label_router_and_tool_schema_budget():
    """Sprint C: resolve_capabilities returns exact sets and every tool schema is < 450 chars."""
    from app.agent.guardrails import (
        CAP_DOCS,
        CAP_GITHUB,
        CAP_JOBS,
        resolve_capabilities,
    )
    from app.agent.tools import tools

    caps = resolve_capabilities(
        "Find remote Python jobs matching https://github.com/octocat and my resume",
        attached_files=["resume.pdf"],
    )
    assert caps == {CAP_JOBS, CAP_GITHUB, CAP_DOCS}
    assert resolve_capabilities("How do I answer Tell me about yourself?") == set()

    from langchain_core.utils.function_calling import convert_to_openai_tool

    for tool_obj in tools:
        doc = tool_obj.description or ""
        assert len(doc) < 180, f"{tool_obj.name} docstring too long: {len(doc)} chars"
        openai_schema = json.dumps(convert_to_openai_tool(tool_obj), separators=(",", ":"))
        assert len(openai_schema) < 450, f"{tool_obj.name} schema too large: {len(openai_schema)} chars ({openai_schema})"


def test_sprint_d_sse_citation_verifier_flags_unverified_urls(monkeypatch):
    """Sprint D: post-stream citation allowlist separates verified tool URLs from unverified links."""
    from app.api.routes import chat as chat_mod

    verified_url = "https://jobs.lever.co/acme/123"
    fake_url = "https://hallucinated.example/fake-role"

    async def fake_iter(*args, **kwargs):
        yield (
            "updates",
            {
                "tools": {
                    "messages": [
                        ToolMessage(
                            content=json.dumps({"listings": [{"url": verified_url}]}),
                            tool_call_id="tc-1",
                            name="search_job_listings",
                        )
                    ]
                }
            },
        )
        yield (
            "messages",
            (
                AIMessageChunk(content=f"Verified: {verified_url} | Unverified: {fake_url}"),
                {"langgraph_node": "Chatnode"},
            ),
        )

    monkeypatch.setattr(chat_mod, "_iter_graph_events", fake_iter)

    async def _run():
        raw_events = []
        async for chunk in chat_mod._stream_graph_turn(
            HumanMessage(content="Find backend jobs"),
            {"configurable": {"thread_id": "t-cit", "user_id": "u1"}},
            "t-cit",
        ):
            assert chunk.startswith("data: ")
            raw_events.append(json.loads(chunk[6:].strip()))
        return raw_events

    events = asyncio.run(_run())
    types = [e["type"] for e in events]
    assert "token" in types
    assert "citations" in types
    assert types.index("token") < types.index("citations")
    cit = [e for e in events if e["type"] == "citations"][0]
    assert verified_url in cit["verified"]
    assert fake_url in cit["unverified"]
    assert all("ToolMessage" not in json.dumps(e) for e in events)
