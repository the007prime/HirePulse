import asyncio
import json
import logging
import re
import threading
import uuid
from typing import AsyncIterator, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

from app.agent.graph import chatbot, maybe_update_thread_summary
from app.agent.guardrails import REPLIES, classify_turn, classify_turn_async
from app.api.schemas.chat import ChatRequest, RegenerateRequest
from app.auth.security import get_current_user
from app.memory.stm import (
    find_parent_checkpoint_for_turn,
    is_thread_owner,
    register_user_thread,
)
from app.rag.pipeline import rag_system

router = APIRouter()
logger = logging.getLogger(__name__)
_DEFAULT_SYNC_CLASSIFIER = classify_turn
_URL_EXTRACT_RE = re.compile(r"https?://[^\s)\]>\"'`]+")

_TOOL_STATUS_MESSAGES = {
    "search_job_listings": ("searching", "Searching and verifying employer job boards..."),
    "search_latest_news": ("searching", "Searching latest career & industry news..."),
    "scrape_web_content": ("reading", "Reading web sources..."),
    "browse_webpage": ("reading", "Reading webpage content..."),
    "evaluate_github_profile": ("reading", "Analyzing GitHub profile & repositories..."),
    "search_knowledge_base": ("reading", "Searching uploaded documents..."),
    "save_user_memory": ("drafting", "Saving preference to memory..."),
    "recall_user_memories": ("reading", "Recalling saved preferences..."),
}


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _extract_chunk_text(msg) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return ""


def _needs_sync_stream(graph_obj) -> bool:
    """Return True when the compiled graph uses a sync-only checkpointer (e.g. PostgresSaver)."""
    cp = getattr(graph_obj, "checkpointer", None)
    if cp is None or not hasattr(graph_obj, "stream"):
        return False
    return type(cp).aget_tuple is BaseCheckpointSaver.aget_tuple


async def _iter_graph_events(incoming: HumanMessage, config: dict) -> AsyncIterator[tuple]:
    """Yield (mode, chunk) from chatbot.astream, or bridge sync chatbot.stream via a thread queue."""
    if not _needs_sync_stream(chatbot):
        async for item in chatbot.astream(
            {"messages": [incoming]},
            config=config,
            stream_mode=["messages", "updates"],
        ):
            yield item
        return

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop_event = threading.Event()
    sentinel = object()

    def _worker():
        try:
            for item in chatbot.stream(
                {"messages": [incoming]},
                config=config,
                stream_mode=["messages", "updates"],
            ):
                if stop_event.is_set():
                    break
                loop.call_soon_threadsafe(queue.put_nowait, ("item", item))
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", sentinel))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    try:
        while True:
            kind, payload = await queue.get()
            if kind == "done":
                break
            if kind == "error":
                raise payload
            yield payload
    finally:
        stop_event.set()


def _expand_job_results(raw_content: str) -> Optional[dict]:
    if not isinstance(raw_content, str) or not raw_content.strip():
        return None
    try:
        payload = json.loads(raw_content)
    except ValueError:
        return None
    if not isinstance(payload, dict) or "listings" not in payload:
        return None
    rows = payload.get("listings") or []
    cols = payload.get("columns")
    if isinstance(cols, list) and rows and isinstance(rows[0], list):
        listings = [dict(zip(cols, row)) for row in rows if isinstance(row, list)]
    else:
        listings = [r for r in rows if isinstance(r, dict)]
    out = {"status": payload.get("status", "ok"), "listings": listings}
    for key in ("roles", "checked_candidates", "unknown_count", "coverage_summary"):
        if key in payload:
            out[key] = payload[key]
    return out


def _extract_urls(text: str) -> set[str]:
    urls: set[str] = set()
    for raw in _URL_EXTRACT_RE.findall(text or ""):
        u = raw.rstrip(".,;:!?")
        while u.endswith(")") and u.count(")") > u.count("("):
            u = u[:-1]
        if u:
            urls.add(u)
    return urls


async def _classify_turn_for_request(messages, attached_files=()):
    """Use async classifier in production while honoring sync `classify_turn` monkeypatches in tests."""
    if classify_turn is not _DEFAULT_SYNC_CLASSIFIER:
        try:
            return classify_turn(messages, attached_files=attached_files)
        except TypeError:
            return classify_turn(messages)
    return await classify_turn_async(messages, attached_files=attached_files)


async def _stream_graph_turn(
    incoming: HumanMessage,
    config: dict,
    thread_id: str,
    request: Optional[Request] = None,
) -> AsyncIterator[str]:
    """Stream true progressive tokens, tool statuses, and post-stream citations from LangGraph."""
    emitted_tokens = False
    emitted_drafting = False
    verified_urls: set[str] = set()
    verified_github_owners: set[str] = set()
    emitted_text_parts: list[str] = []
    latest_job_results: Optional[dict] = None

    if "github.com/" in (incoming.content or "").lower():
        yield _sse({"type": "status", "stage": "reading", "message": "Analyzing GitHub profile & repositories..."})

    try:
        async for mode, chunk in _iter_graph_events(incoming, config):
            if request is not None and await request.is_disconnected():
                return

            if mode == "messages":
                msg, metadata = chunk
                node = (metadata or {}).get("langgraph_node", "")
                if node != "Chatnode":
                    continue
                if not isinstance(msg, (AIMessageChunk, AIMessage)):
                    continue
                if getattr(msg, "tool_calls", None) or getattr(msg, "tool_call_chunks", None):
                    continue
                text = _extract_chunk_text(msg)
                if text:
                    if not emitted_drafting:
                        emitted_drafting = True
                        yield _sse({"type": "status", "stage": "drafting", "message": "Drafting response..."})
                    emitted_tokens = True
                    emitted_text_parts.append(text)
                    yield _sse({"type": "token", "content": text})

            elif mode == "updates" and isinstance(chunk, dict):
                # Collect verified URLs from scope_guard (linked_pages & GitHub target)
                sg_upd = chunk.get("scope_guard")
                if isinstance(sg_upd, dict):
                    for page in sg_upd.get("linked_pages") or []:
                        if isinstance(page, dict) and page.get("url"):
                            verified_urls.add(str(page["url"]))
                    target = sg_upd.get("portfolio_target")
                    if isinstance(target, str) and target:
                        owner = target.split("/", 1)[0].lower()
                        verified_github_owners.add(owner)
                        verified_urls.add(f"https://github.com/{target}")
                        verified_urls.add(f"https://github.com/{owner}")

                # Collect verified URLs & structured job cards from ToolMessages
                tools_upd = chunk.get("tools")
                if isinstance(tools_upd, dict):
                    for t_msg in tools_upd.get("messages") or []:
                        if isinstance(t_msg, ToolMessage):
                            raw_t = _extract_chunk_text(t_msg)
                            verified_urls.update(_extract_urls(raw_t))
                            if getattr(t_msg, "name", "") == "search_job_listings":
                                parsed_jobs = _expand_job_results(raw_t)
                                if parsed_jobs is not None:
                                    latest_job_results = parsed_jobs
                                    for card in parsed_jobs.get("listings") or []:
                                        if isinstance(card, dict) and card.get("url"):
                                            verified_urls.add(str(card["url"]))

                # Emit tool-activity status events
                chat_upd = chunk.get("Chatnode")
                if isinstance(chat_upd, dict) and chat_upd.get("messages"):
                    last_msg = chat_upd["messages"][-1]
                    tool_calls = getattr(last_msg, "tool_calls", None) or []
                    if tool_calls:
                        t_name = tool_calls[0].get("name", "")
                        stage, status_msg = _TOOL_STATUS_MESSAGES.get(
                            t_name, ("searching", f"Running {t_name}...")
                        )
                        yield _sse({"type": "status", "stage": stage, "message": status_msg})
                    elif not emitted_tokens and isinstance(last_msg, AIMessage) and last_msg.content:
                        final_txt = _extract_chunk_text(last_msg)
                        emitted_tokens = True
                        emitted_text_parts.append(final_txt)
                        yield _sse({"type": "token", "content": final_txt})

                # Fallback for scope_reply or optional sync output_scope_check
                for node_name in ("output_scope_check", "scope_reply"):
                    upd = chunk.get(node_name)
                    if isinstance(upd, dict) and upd.get("messages") and not emitted_tokens:
                        text = _extract_chunk_text(upd["messages"][-1])
                        if text:
                            emitted_tokens = True
                            emitted_text_parts.append(text)
                            yield _sse({"type": "token", "content": text})
    except asyncio.CancelledError:
        return

    if latest_job_results is not None:
        yield _sse({"type": "job_results", **latest_job_results})

    # Sprint D: Deterministic zero-TTFT post-stream citation allowlist check
    cited = _extract_urls("".join(emitted_text_parts))
    if cited:
        def _is_verified(u: str) -> bool:
            if u in verified_urls:
                return True
            lower_u = u.lower()
            for owner in verified_github_owners:
                if lower_u == f"https://github.com/{owner}" or lower_u.startswith(f"https://github.com/{owner}/"):
                    return True
            return False

        verified = sorted(u for u in cited if _is_verified(u))
        unverified = sorted(u for u in cited if not _is_verified(u))
        if unverified:
            logger.warning("Unverified citations detected in thread %s: %s", thread_id, unverified)
        yield _sse({"type": "citations", "verified": verified, "unverified": unverified})


@router.post("/chat")
async def chat_stream(
    req: ChatRequest,
    background_tasks: BackgroundTasks = None,
    request: Request = None,
    current_user: dict = Depends(get_current_user),
):
    message_text = (req.message or "").strip()
    if not message_text:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    thread_id = req.thread_id or str(uuid.uuid4())
    if req.thread_id and not is_thread_owner(current_user["id"], thread_id):
        raise HTTPException(status_code=403, detail="Unauthorized access")

    register_user_thread(current_user["id"], thread_id)
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": current_user["id"],
        }
    }

    async def event_generator():
        try:
            yield _sse({"type": "meta", "thread_id": thread_id})
            incoming = HumanMessage(content=message_text)
            prior = (
                (await asyncio.to_thread(chatbot.get_state, config)).values.get("messages", [])
                if req.thread_id
                else []
            )
            attached_files = (
                await asyncio.to_thread(rag_system.get_thread_files, thread_id)
                if thread_id
                else []
            )
            route = await _classify_turn_for_request([*prior, incoming], attached_files=attached_files)

            if route in {"out_of_scope", "unavailable"}:
                yield _sse({"type": "token", "content": REPLIES[route]})
                yield _sse({"type": "done", "thread_id": thread_id})
                return

            config["configurable"]["validated_scope"] = route
            async for frame in _stream_graph_turn(incoming, config, thread_id, request=request):
                yield frame

            yield _sse({"type": "done", "thread_id": thread_id})
            if background_tasks is not None:
                background_tasks.add_task(maybe_update_thread_summary, thread_id)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception("Chat stream error for thread %s", thread_id)
            yield _sse({"type": "error", "error": str(exc) or type(exc).__name__})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/regenerate")
async def regenerate_stream(
    req: RegenerateRequest,
    background_tasks: BackgroundTasks = None,
    request: Request = None,
    current_user: dict = Depends(get_current_user),
):
    """Rewind to the parent checkpoint of the target turn and stream a clean regenerated response."""
    thread_id = req.thread_id
    if not is_thread_owner(current_user["id"], thread_id):
        raise HTTPException(status_code=403, detail="Unauthorized access")

    parent_config, prompt_text = find_parent_checkpoint_for_turn(
        chatbot, thread_id, target_message_index=req.message_index
    )
    if not prompt_text:
        raise HTTPException(status_code=400, detail="No user message found to regenerate")

    configurable = dict((parent_config or {}).get("configurable") or {})
    configurable["thread_id"] = thread_id
    configurable["user_id"] = current_user["id"]
    config = {"configurable": configurable}

    async def event_generator():
        try:
            yield _sse({"type": "meta", "thread_id": thread_id})
            incoming = HumanMessage(content=prompt_text)
            prior = (
                (await asyncio.to_thread(chatbot.get_state, config)).values.get("messages", [])
                if parent_config
                else []
            )
            attached_files = await asyncio.to_thread(rag_system.get_thread_files, thread_id)
            route = await _classify_turn_for_request([*prior, incoming], attached_files=attached_files)

            if route in {"out_of_scope", "unavailable"}:
                yield _sse({"type": "token", "content": REPLIES[route]})
                yield _sse({"type": "done", "thread_id": thread_id})
                return

            config["configurable"]["validated_scope"] = route
            async for frame in _stream_graph_turn(incoming, config, thread_id, request=request):
                yield frame

            yield _sse({"type": "done", "thread_id": thread_id})
            if background_tasks is not None:
                background_tasks.add_task(maybe_update_thread_summary, thread_id)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception("Chat stream error for thread %s", thread_id)
            yield _sse({"type": "error", "error": str(exc) or type(exc).__name__})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
