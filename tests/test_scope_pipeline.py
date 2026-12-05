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
    tool = runtime.web_tools
    titles = ["Senior Backend Developer", "Backend Engineer", "Sales Engineer",
              "Backend Engineer Manager", "Backend Engineer", "Backend Engineer"]
    urls = [f"https://careers.example/jobs/{i}" for i in range(8)]
    hits = [{"url": url, "snippet": "Backend Engineer job opening"} for url in urls]
    search = Mock(return_value=(hits, []))
    monkeypatch.setattr(tool, "_run_web_search", search)

    def fetch(url):
        i = urls.index(url)
        if i == 6:
            return url, "<h1>Backend Engineer jobs near you</h1>"
        if i == 7:
            raise OSError("offline")
        posting = {"@type": "JobPosting", "title": titles[i],
                   "hiringOrganization": {"name": "Example"}}
        if i == 4:
            posting["validThrough"] = "2020-01-01"
        payload = json.dumps({"@graph": [posting]})
        final = urls[1] + "?utm_source=ref" if i == 5 else url
        return final, f'<script type="application/ld+json">{payload}</script>'

    monkeypatch.setattr(tool, "fetch_public_page", fetch)
    data = json.loads(tool.search_job_listings.invoke({"roles": ["Backend Engineer"], "location": "India"}))
    assert [(x["url"], x["match"]) for x in data["listings"]] == [(urls[1], "exact"), (urls[0], "related")]
    assert "India" in search.call_args.args[0]
    assert search.call_args.kwargs["prefer_news"] is False


def test_listing_search_multiple_roles_and_no_results(runtime, monkeypatch):
    tool = runtime.web_tools
    search = Mock(return_value=([], ["offline"]))
    monkeypatch.setattr(tool, "_run_web_search", search)
    data = json.loads(tool.search_job_listings.invoke({"roles": ["Civil Engineer", "Architect"]}))
    assert search.call_count == 2
    assert data["listings"] == []
    assert "unavailable" in data["status"]


def test_search_fallback_reads_each_result_card(runtime, monkeypatch):
    from unittest.mock import MagicMock
    client = MagicMock()
    client.__enter__.return_value.post.return_value = SimpleNamespace(status_code=200, text="""
        <div class="result"><h2><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fjob%3Fid%3D1">Engineer</a></h2>
        <a class="result__snippet">Opening in India</a></div>
        <div class="result"><a class="result__a" href="https://example.org/other">Other</a></div>""")
    monkeypatch.setattr(runtime.web_tools.httpx, "Client", lambda **kwargs: client)
    results = runtime.web_tools._search_httpx_fallback("engineer", max_results=1)
    assert [(r["url"], r["title"], r["snippet"]) for r in results] == [
        ("https://example.org/job?id=1", "Engineer", "Opening in India")]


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


def test_retry_discovers_board_and_verifies_details(runtime, monkeypatch):
    tool = runtime.web_tools
    board = "https://boards-api.greenhouse.io/v1/boards/acme/jobs"
    search = Mock(side_effect=[
        ([{"url": "https://example.org/article"}], []),
        ([{"url": "https://job-boards.greenhouse.io/acme"},
          {"url": "https://boards.greenhouse.io/acme/jobs/11"}], []),
    ])
    jobs = [{"id": i, "title": title, "location": {"name": place},
             "absolute_url": f"https://example.org/jobs/{i}", "company_name": "Acme",
             "content": "Build RAG pipelines."}
            for i, title, place in [(11, "AI Engineer I, Retrieval", "Remote - India"),
                                    (12, "Junior RAG Engineer", "Remote"),
                                    (13, "Junior RAG Engineer", "Remote - US only"),
                                    (14, "Senior RAG Engineer", "Remote - India")]]
    pages = {"https://example.org/article": "<h1>Job search advice</h1>", board: json.dumps({"jobs": jobs})}
    pages.update({f"{board}/{job['id']}": json.dumps(job) for job in jobs})
    fetch = Mock(side_effect=lambda url: (url, pages[url]))
    monkeypatch.setattr(tool, "_run_web_search", search)
    monkeypatch.setattr(tool, "fetch_public_page", fetch)
    result = json.loads(tool.search_job_listings.invoke({"roles": ["Junior RAG Engineer"], "location": "remote from India"}))
    assert [(row["title"], row["eligibility"]) for row in result["listings"]] == [
        ("AI Engineer I, Retrieval", "confirmed"), ("Junior RAG Engineer", "unconfirmed")]
    fetched = [call.args[0] for call in fetch.call_args_list]
    assert fetched.count(board) == 1 and f"{board}/14" not in fetched
    assert search.call_count == 2


def test_stop_after_five_eligible_matches(runtime, monkeypatch):
    tool = runtime.web_tools
    urls = [f"https://example.org/jobs/{i}" for i in range(5)]
    search = Mock(return_value=([{"url": url} for url in urls], []))
    posting = {"@type": "JobPosting", "title": "Backend Engineer", "jobLocationType": "TELECOMMUTE",
               "applicantLocationRequirements": {"name": "India"}}
    html = '<script type="application/ld+json">' + json.dumps(posting) + '</script>'
    monkeypatch.setattr(tool, "_run_web_search", search)
    monkeypatch.setattr(tool, "fetch_public_page", lambda url: (url, html))
    result = json.loads(tool.search_job_listings.invoke({"roles": ["Backend Engineer"], "location": "remote from India"}))
    assert [row["url"] for row in result["listings"] if row["eligibility"] == "confirmed"] == urls
    search.assert_called_once()


def test_configured_board_survives_search_outage(runtime, monkeypatch):
    tool = runtime.web_tools
    monkeypatch.setenv("GREENHOUSE_BOARD_TOKENS", "acme")
    monkeypatch.setattr(tool, "_run_web_search", Mock(return_value=([], ["unavailable"])))
    item = {"title": "Civil Engineer", "id": 1, "absolute_url": "https://example.org/job/1"}

    def fetch(url):
        return url, json.dumps({"jobs": [item]} if url.endswith("/jobs") else item)

    monkeypatch.setattr(tool, "fetch_public_page", fetch)
    data = json.loads(tool.search_job_listings.invoke({"roles": ["Civil Engineer"]}))
    assert [row["url"] for row in data["listings"]] == [item["absolute_url"]]


def test_firecrawl_recovers_job_shell_but_never_overrides_expiry(runtime, monkeypatch):
    tool = runtime.web_tools
    urls = [f"https://careers.example/jobs/{i}" for i in range(5)]
    hits = [{"url": url} for url in urls]
    monkeypatch.setattr(tool, "_run_web_search", Mock(return_value=(hits, [])))
    expired = '<script type="application/ld+json">{"@type":"JobPosting","title":"Backend Engineer","validThrough":"2000-01-01"}</script>'
    monkeypatch.setattr(tool, "fetch_public_page", lambda u: (u, expired if u == urls[0] else "<main>Loading</main>"))
    monkeypatch.setattr(tool, "FIRECRAWL_API_KEY", "offline-test")
    html = '<h1>Backend Engineer</h1><a href="/apply">Apply now</a>'
    rendered = Mock(side_effect=lambda u, timeout: (u, html if u == urls[1] else "<h1>Jobs</h1>"))
    monkeypatch.setattr(tool, "render_job_page", rendered)
    data = json.loads(tool.search_job_listings.invoke({"roles": ["Backend Engineer"], "location": "India"}))
    assert [(x["url"], x["eligibility"]) for x in data["listings"]] == [(urls[1], "unconfirmed")]
    assert [call.args[0] for call in rendered.call_args_list] == urls[1:4]


def test_firecrawl_render_transport(runtime, monkeypatch):
    import httpx
    scraper = runtime.scraper
    page = "https://careers.example/jobs/42"
    from unittest.mock import MagicMock
    client = MagicMock()
    post = client.__enter__.return_value.post
    post.return_value.json.return_value = {"success": True, "data": {"metadata": {"url": page}, "rawHtml": "<main>job</main>"}}
    monkeypatch.setattr(scraper, "FIRECRAWL_API_KEY", "offline-test")
    monkeypatch.setattr(scraper, "validate_public_url", lambda url: (True, url))
    monkeypatch.setattr(scraper.httpx, "Client", lambda **kwargs: client)
    assert scraper.render_job_page(page, 5) == (page, "<main>job</main>")
    assert post.call_args.kwargs["json"]["formats"] == ["rawHtml"]
    post.side_effect = httpx.ReadTimeout("timeout")
    assert scraper.render_job_page(page, 5) == (page, "")
