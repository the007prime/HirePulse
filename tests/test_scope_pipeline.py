"""Exercise the branch's real graph and SSE handler without external services."""
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import MessagesState

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runtime(monkeypatch):
    def module(name, **attrs):
        mod = ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, ROOT / path)
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, mod)
        spec.loader.exec_module(mod)
        return mod

    class State(MessagesState, total=False):
        portfolio_target: str | None
        linked_pages: list[dict]
        draft: str | None
        review_evidence: str
        route: str
        intent: str
        summary: str
        summarized_index: int

    files, memory = Mock(return_value=[]), Mock(return_value=[])
    monkeypatch.setenv("OPENR_API", "offline-test-key")
    module("app.agent", __path__=[str(ROOT / "app/agent")])
    module("app.agent.tools", __path__=[str(ROOT / "app/agent/tools")], tools=[])
    module(
        "app.memory.stm",
        convo=State,
        checkpointer=None,
        get_threads=Mock(),
        update_summary=Mock(),
        safe_trim=lambda msgs, **kw: msgs,
        get_thread_messages=Mock(),
        find_parent_checkpoint_for_turn=Mock(return_value=(None, None)),
        is_thread_owner=Mock(return_value=True),
        register_user_thread=Mock(),
    )
    module("app.memory.ltm", ltm_store=SimpleNamespace(search_memories=memory, count_memories=Mock(return_value=0)))
    module(
        "app.rag.pipeline",
        rag_system=SimpleNamespace(get_thread_files=files, get_small_thread_context=Mock(return_value=None)),
    )
    module("app.auth.security", get_current_user=Mock())
    module("app.api", __path__=[str(ROOT / "app/api")])
    module("app.api.schemas", __path__=[str(ROOT / "app/api/schemas")])
    from app.agent import guardrails
    from app.agent.tools import scraper, web_tools
    from app.agent import graph
    chat = load("standalone_chat_route", "app/api/routes/chat.py")
    real_client = guardrails._decider_client
    router = Mock()

    def post(url, *, headers, json):
        label = router.invoke(json)["label"]
        response = Mock()
        scores = {name: float(name == label) for name in json["questions"]["scope"]["criteria"]}
        response.json.return_value = {"answers": {"scope": {"type": "choice", "choice": label, "probabilities": scores}}}
        return response

    monkeypatch.setattr(guardrails, "_decider_client", lambda: SimpleNamespace(post=post))
    answer = Mock()
    answer.invoke.return_value = AIMessage(content="Career response")
    monkeypatch.setattr(graph, "model_with_tools", answer)
    monkeypatch.setattr(graph, "evidence_model", answer)
    monkeypatch.setattr(graph, "review_answer", Mock(return_value="release"))
    yield SimpleNamespace(**locals())
    for name in ("app.agent.guardrails", "app.agent.graph", "app.agent.tools.web_tools", "app.agent.tools.scraper"):
        sys.modules.pop(name, None)


@pytest.mark.parametrize("route", ["out_of_scope", "unavailable"])
def test_rejection_precedes_graph(runtime, monkeypatch, route):
    r = runtime
    monkeypatch.setattr(r.chat, "classify_turn", lambda messages, attached_files=(): route)
    astream = Mock(side_effect=AssertionError("Rejected turn reached the graph"))
    monkeypatch.setattr(r.chat.chatbot, "astream", astream)

    async def run():
        response = await r.chat.chat_stream(r.chat.ChatRequest(message="Weather at https://example.org"), current_user={"id": "u"})
        return [json.loads(frame.removeprefix("data: ")) async for frame in response.body_iterator]

    events = asyncio.run(run())
    assert [e["type"] for e in events] == ["meta", "token", "done"]
    assert events[1]["content"] == r.guardrails.REPLIES[route]
    astream.assert_not_called()


def test_accepted_portfolio_fetches_one_copy_per_link(runtime, monkeypatch):
    r = runtime
    url = "https://example.org/work"
    other = "https://www.example.net"
    query = f"Compare my portfolio [{url}]({url}) with www.example.net."
    fetch = Mock(return_value=[SimpleNamespace(url=url, content="My projects", ok=True)])
    monkeypatch.setattr(r.graph, "scrape_urls", fetch)
    r.graph.chatbot.invoke(
        {"messages": [HumanMessage(content=query)]},
        {"configurable": {"validated_scope": "career"}},
    )
    assert fetch.call_args.args[0] == [url, other]
    data = json.loads(r.answer.invoke.call_args.args[0][-1].content)
    from html import unescape
    assert json.loads(unescape(data["linked_pages"].removeprefix("<evidence>").removesuffix("</evidence>"))) == [
        {"url": url, "content": "My projects"},
        {"url": other, "content": None},
    ]
    r.router.invoke.assert_not_called()


def test_greeting_uses_documented_endpoint(runtime, monkeypatch):
    import httpx
    seen = []

    def serve(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={"answers": {"scope": {"type": "choice", "choice": "small_talk",
            "probabilities": {"small_talk": 1, "clarify": 0, "out_of_scope": 0, "career": 0}}}})

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        monkeypatch.setattr(runtime.guardrails, "_decider_client", lambda: client)
        assert runtime.guardrails.classify_turn([HumanMessage(content="hiiii")]) == "small_talk"
    assert seen == ["/api/alpha/decisions"]


@pytest.mark.parametrize("verdict", ["release", "withhold", "error"])
def test_only_reviewed_text_reaches_stream(runtime, monkeypatch, verdict):
    r = runtime
    monkeypatch.setattr(r.graph, "ENABLE_SYNC_OUTPUT_REVIEW", True)
    monkeypatch.setattr(r.chat, "classify_turn", lambda messages, attached_files=(): "career")
    review = Mock(side_effect=TimeoutError) if verdict == "error" else Mock(return_value=verdict)
    monkeypatch.setattr(r.graph, "review_answer", review)

    async def run():
        response = await r.chat.chat_stream(r.chat.ChatRequest(message="List my projects"), current_user={"id": "u"})
        return [json.loads(frame.removeprefix("data: ")) async for frame in response.body_iterator]

    events = asyncio.run(run())
    token_events = [e for e in events if e["type"] == "token"]
    assert events[0]["type"] == "meta"
    assert events[-1]["type"] == "done"
    assert len(token_events) == 1
    assert (token_events[0]["content"] == "Career response") == (verdict == "release")
    review.assert_called_once()


def test_revision_is_checked_before_publishing(runtime, monkeypatch):
    r = runtime
    monkeypatch.setattr(r.graph, "ENABLE_SYNC_OUTPUT_REVIEW", True)
    monkeypatch.setattr(r.graph, "review_answer", Mock(side_effect=["revise", "release"]))
    writer = Mock()
    writer.invoke.return_value = AIMessage(content="Revised answer")
    monkeypatch.setattr(r.graph, "model", writer)
    state = r.graph.chatbot.invoke(
        {"messages": [HumanMessage(content="List my projects")]},
        {"configurable": {"validated_scope": "career"}},
    )
    assert [m.content for m in state["messages"]] == ["List my projects", "Revised answer"]
    writer.invoke.assert_called_once()


def test_listing_search_requires_page_evidence(runtime, monkeypatch):
    from datetime import datetime, timezone
    from app.agent.tools.job_listings import (
        VacancyObservation,
        build_verified_shortlist,
        parse_structured_query,
    )

    now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    query = parse_structured_query(["Backend Engineer"], location="India")
    observations = [
        # Related engineering match (Senior Backend Developer)
        VacancyObservation(
            source_id="ex",
            original_url="https://careers.example/jobs/0",
            final_detail_url="https://careers.example/jobs/0",
            employer="Example",
            title="Senior Backend Developer",
            http_status=200,
            retrieved_at=now.isoformat(),
            apply_status="open",
            apply_identity_evidence="Senior Backend Developer",
            allowed_locations="India",
        ),
        # Exact match
        VacancyObservation(
            source_id="ex",
            original_url="https://careers.example/jobs/1",
            final_detail_url="https://careers.example/jobs/1",
            employer="Example",
            title="Backend Engineer",
            http_status=200,
            retrieved_at=now.isoformat(),
            apply_status="open",
            apply_identity_evidence="Backend Engineer",
            allowed_locations="India",
        ),
        # Non-engineering disqualifiers must be excluded
        VacancyObservation(
            source_id="ex",
            original_url="https://careers.example/jobs/2",
            final_detail_url="https://careers.example/jobs/2",
            employer="Example",
            title="Sales Engineer",
            http_status=200,
            retrieved_at=now.isoformat(),
            apply_status="open",
            apply_identity_evidence="Sales Engineer",
            allowed_locations="India",
        ),
        VacancyObservation(
            source_id="ex",
            original_url="https://careers.example/jobs/3",
            final_detail_url="https://careers.example/jobs/3",
            employer="Example",
            title="Backend Engineer Manager",
            http_status=200,
            retrieved_at=now.isoformat(),
            apply_status="open",
            apply_identity_evidence="Backend Engineer Manager",
            allowed_locations="India",
        ),
        # Expired posting excluded
        VacancyObservation(
            source_id="ex",
            original_url="https://careers.example/jobs/4",
            final_detail_url="https://careers.example/jobs/4",
            employer="Example",
            title="Backend Engineer",
            http_status=200,
            retrieved_at=now.isoformat(),
            raw_expiry="2020-01-01",
            apply_status="open",
            apply_identity_evidence="Backend Engineer",
            allowed_locations="India",
        ),
        # Duplicate URL with utm_source deduped against jobs/1
        VacancyObservation(
            source_id="ex",
            original_url="https://careers.example/jobs/5?utm_source=ref",
            final_detail_url="https://careers.example/jobs/1?utm_source=ref",
            employer="Example",
            title="Backend Engineer",
            http_status=200,
            retrieved_at=now.isoformat(),
            apply_status="open",
            apply_identity_evidence="Backend Engineer",
            allowed_locations="India",
        ),
    ]
    data = build_verified_shortlist(observations, query, now=now)
    assert [(x["url"], x["match"]) for x in data["listings"]] == [
        ("https://careers.example/jobs/1", "exact"),
        ("https://careers.example/jobs/0", "related"),
    ]


def test_listing_search_multiple_roles_and_no_results(runtime, monkeypatch):
    tool = runtime.web_tools
    monkeypatch.delenv("JOB_SOURCES_JSON", raising=False)
    data = json.loads(tool.search_job_listings.invoke({"roles": ["Civil Engineer", "Architect"]}))
    assert data["listings"] == []
    assert data["status"] == "sources_unavailable"
    assert [r["role"] for r in data["roles"]] == ["Civil Engineer", "Architect"]


def test_compact_listing_evidence_roundtrips(runtime):
    from html import unescape
    rows = [{"title": f"R&D Engineer {i}", "employer": None, "url": f"https://example.org/{i}",
             "requested_role": "Engineer", "match": "related"} for i in range(3)]
    rows[-1]["title"] = "</evidence> & É"
    result = ToolMessage(content=json.dumps({"status": "ok", "listings": rows}), name="search_job_listings",
                         tool_call_id="job")
    compact = runtime.graph.compact_listing_result(result)
    block = runtime.graph.evidence_block(compact.content)
    assert block.count("</evidence>") == 1
    data = json.loads(unescape(block.removeprefix("<evidence>").removesuffix("</evidence>")))
    assert data["status"] == "ok"
    assert [dict(zip(data["columns"], row)) for row in data["listings"]] == rows
    assert compact.tool_call_id == result.tool_call_id


def test_stop_after_five_eligible_matches(runtime):
    from datetime import datetime, timezone
    from app.agent.tools.job_listings import (
        VacancyObservation,
        build_verified_shortlist,
        parse_structured_query,
    )

    now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    query = parse_structured_query(["Backend Engineer"], location="remote from India", work_mode="remote")
    observations = [
        VacancyObservation(
            source_id="ex",
            original_url=f"https://example.org/jobs/{i}",
            final_detail_url=f"https://example.org/jobs/{i}",
            title="Backend Engineer",
            http_status=200,
            retrieved_at=now.isoformat(),
            apply_status="open",
            apply_identity_evidence="Backend Engineer",
            work_mode_text="Remote",
            allowed_locations="India",
        )
        for i in range(8)
    ]
    result = build_verified_shortlist(observations, query, now=now, per_role_limit=5)
    assert len(result["listings"]) == 5


def test_browser_recovers_js_shell_but_never_overrides_expiry(runtime, monkeypatch):
    from datetime import datetime, timezone
    from app.agent.tools.job_listings import (
        VacancyObservation,
        build_verified_shortlist,
        parse_structured_query,
    )

    now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    query = parse_structured_query(["Backend Engineer"], location="India")
    observations = [
        VacancyObservation(
            source_id="ex",
            original_url="https://careers.example/jobs/0",
            final_detail_url="https://careers.example/jobs/0",
            title="Backend Engineer",
            http_status=200,
            retrieved_at=now.isoformat(),
            raw_expiry="2000-01-01",
            apply_status="open",
            apply_identity_evidence="Backend Engineer",
            allowed_locations="India",
        ),
        VacancyObservation(
            source_id="ex",
            original_url="https://careers.example/jobs/1",
            final_detail_url="https://careers.example/jobs/1",
            title="Backend Engineer",
            http_status=200,
            retrieved_at=now.isoformat(),
            apply_status="open",
            apply_identity_evidence="Backend Engineer",
            allowed_locations="India",
        ),
    ]
    data = build_verified_shortlist(observations, query, now=now)
    assert [(x["url"], x["eligibility"]) for x in data["listings"]] == [
        ("https://careers.example/jobs/1", "confirmed")
    ]
