import asyncio
import logging
import threading
from typing import Dict, List, Optional
from typing_extensions import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph.message import add_messages
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import DATABASE_URL

logger = logging.getLogger(__name__)


# 1. State Schema for Short-Term / Working Memory
class convo(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    summary: str
    portfolio_target: Optional[str]
    linked_pages: list[dict]
    draft: Optional[str]
    review_evidence: str
    route: str
    intent: str
    capabilities: list[str]
    summarized_index: int


# 2. Lazy Shared PostgreSQL Pool & Hybrid Sync/Async Checkpointer
_pool: Optional[ConnectionPool] = None
_checkpointer: Optional[PostgresSaver] = None
_pool_lock = threading.RLock()


def get_pool() -> ConnectionPool:
    """Return the shared lazily-initialized PostgreSQL ConnectionPool."""
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = ConnectionPool(
                    conninfo=DATABASE_URL,
                    min_size=2,
                    max_size=20,
                    timeout=10.0,
                    open=True,
                    kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                )
    return _pool


def get_checkpointer() -> PostgresSaver:
    """Return the shared lazily-initialized PostgresSaver."""
    global _checkpointer
    if _checkpointer is None:
        pool = get_pool()
        with _pool_lock:
            if _checkpointer is None:
                _checkpointer = PostgresSaver(conn=pool)
    return _checkpointer


def close_pool() -> None:
    """Close the shared PostgreSQL ConnectionPool cleanly on shutdown."""
    global _pool, _checkpointer
    with _pool_lock:
        if _pool is not None:
            _pool.close()
            _pool = None
        _checkpointer = None


class LazyHybridCheckpointer(BaseCheckpointSaver):
    """Zero-import-overhead checkpointer supporting both sync (`invoke`/`get_state`)
    and non-blocking async (`astream`/`ainvoke`) on top of the shared PostgresSaver pool."""

    def get_next_version(self, current: Optional[str], channel: None) -> str:
        return get_checkpointer().get_next_version(current, channel)

    def get_tuple(self, config):
        return get_checkpointer().get_tuple(config)

    def list(self, config, *, filter=None, before=None, limit=None):
        return get_checkpointer().list(config, filter=filter, before=before, limit=limit)

    def put(self, config, checkpoint, metadata, new_versions):
        return get_checkpointer().put(config, checkpoint, metadata, new_versions)

    def put_writes(self, config, writes, task_id, task_path=""):
        return get_checkpointer().put_writes(config, writes, task_id, task_path)

    def delete_thread(self, thread_id: str) -> None:
        return get_checkpointer().delete_thread(thread_id)

    def setup(self) -> None:
        return get_checkpointer().setup()

    async def aget_tuple(self, config):
        return await asyncio.to_thread(self.get_tuple, config)

    async def alist(self, config, *, filter=None, before=None, limit=None):
        items = await asyncio.to_thread(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(self, config, checkpoint, metadata, new_versions):
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    async def aput_writes(self, config, writes, task_id, task_path=""):
        return await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        return await asyncio.to_thread(self.delete_thread, thread_id)


checkpointer = LazyHybridCheckpointer()


def init_db() -> None:
    """Initialize PostgresSaver checkpoint migrations and metadata tables."""
    from app.memory.job_store import init_job_tables

    try:
        get_checkpointer().setup()
        with get_pool().connection() as c:
            with c.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS hidden_threads (
                        thread_id TEXT PRIMARY KEY,
                        hidden_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );"""
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        email TEXT UNIQUE NOT NULL,
                        hashed_password TEXT NOT NULL,
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );"""
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_threads (
                        user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        thread_id TEXT PRIMARY KEY,
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );
                    """
                )
                init_job_tables(cur)
    except Exception as exc:
        logger.warning("PostgresSaver initialization warning: %s", exc)


# 3. Token estimation helper
def count_tokens(messages: list[BaseMessage]) -> int:
    """Rough token estimator: ~4 characters per token + 4 per message."""
    total = 0
    for m in messages:
        c = m.content if isinstance(m.content, str) else str(m.content)
        total += len(c) // 4 + 4
    return total


# 4. Progressive thread summarizer
def update_summary(existing_summary: str, new_msgs: list[BaseMessage], model) -> str:
    """Incrementally update the rolling summary of the current thread."""
    convo_lines = []
    for m in new_msgs:
        if isinstance(m, HumanMessage):
            convo_lines.append(f"User: {m.content}")
        elif isinstance(m, AIMessage) and m.content:
            convo_lines.append(f"Assistant: {m.content}")

    convo_text = "\n".join(convo_lines).strip()
    if not convo_text:
        return existing_summary

    prompt = (
        "Summarize the key facts, user preferences, and context from this conversation concisely (under 150 words):\n"
    )
    if existing_summary:
        prompt = (
            f"Current conversation summary:\n{existing_summary}\n\n"
            f"Update the summary with these new messages, keeping it concise (under 150 words):\n{convo_text}"
        )
    else:
        prompt += convo_text

    try:
        res = model.invoke([SystemMessage(content=prompt)])
        return res.content.strip() if isinstance(res.content, str) else str(res.content)
    except Exception:
        return existing_summary


def _group_turns(msgs: list[BaseMessage]) -> list[list[BaseMessage]]:
    """Group messages into atomic turns starting on a HumanMessage."""
    turns: list[list[BaseMessage]] = []
    current: list[BaseMessage] = []
    for m in msgs:
        if isinstance(m, SystemMessage):
            continue
        if isinstance(m, HumanMessage):
            if current:
                turns.append(current)
            current = [m]
        elif current:
            current.append(m)
    if current:
        turns.append(current)
    return turns


def _compact_turn(turn: list[BaseMessage], max_tokens: int) -> list[BaseMessage]:
    """Deterministically compact a single turn so it fits strictly within max_tokens."""
    if count_tokens(turn) <= max_tokens:
        return turn

    # First, truncate ToolMessage payloads proportionally while preserving turn structure.
    non_tool_tokens = count_tokens([m for m in turn if not isinstance(m, ToolMessage)])
    tool_indices = [i for i, m in enumerate(turn) if isinstance(m, ToolMessage)]
    compacted = list(turn)

    if tool_indices:
        remaining_budget = max(64, max_tokens - non_tool_tokens)
        per_tool_tokens = max(16, remaining_budget // len(tool_indices))
        per_tool_chars = max(32, (per_tool_tokens - 6) * 4)
        suffix = "\n...[truncated]"
        for idx in tool_indices:
            msg = compacted[idx]
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            if len(text) > per_tool_chars:
                cut = max(0, per_tool_chars - len(suffix))
                compacted[idx] = msg.model_copy(update={"content": text[:cut] + suffix})

    if count_tokens(compacted) <= max_tokens:
        return compacted

    # If still over budget (e.g. a very long HumanMessage or AIMessage), truncate longest messages
    # while keeping HumanMessage first and preserving valid tool_call/ToolMessage pairing.
    while count_tokens(compacted) > max_tokens:
        overflow = count_tokens(compacted) - max_tokens
        longest_idx = max(
            range(len(compacted)),
            key=lambda i: len(compacted[i].content if isinstance(compacted[i].content, str) else str(compacted[i].content)),
        )
        msg = compacted[longest_idx]
        text = msg.content if isinstance(msg.content, str) else str(msg.content)
        if len(text) <= 32:
            break
        trim_chars = min(len(text) - 24, max(64, overflow * 4 + 32))
        new_text = text[: max(16, len(text) - trim_chars)] + "...[truncated]"
        compacted[longest_idx] = msg.model_copy(update={"content": new_text})

    return compacted


# 5. Atomic turn-preserving sliding window token trimmer
def safe_trim(msgs: list[BaseMessage], max_tokens: int = 2500) -> list[BaseMessage]:
    """Trim messages to stay strictly within max_tokens, always starting on a HumanMessage
    and never splitting [HumanMessage, AIMessage(tool_calls), ToolMessage...] groups."""
    turns = _group_turns(msgs)
    if not turns:
        return []

    selected: list[list[BaseMessage]] = []
    used_tokens = 0

    for turn in reversed(turns):
        t_tokens = count_tokens(turn)
        if not selected:
            if t_tokens <= max_tokens:
                selected.append(turn)
                used_tokens = t_tokens
            else:
                compacted = _compact_turn(turn, max_tokens)
                selected.append(compacted)
                used_tokens = count_tokens(compacted)
            continue

        if used_tokens + t_tokens <= max_tokens:
            selected.append(turn)
            used_tokens += t_tokens
        else:
            break

    selected.reverse()
    return [m for turn in selected for m in turn]


# 6. Thread retrieval & soft-delete helpers
def hide_thread(thread_id: str) -> None:
    """Soft-delete: hide a thread from the frontend while preserving history in the database."""
    with get_pool().connection() as c:
        with c.cursor() as cur:
            cur.execute(
                """
                INSERT INTO hidden_threads (thread_id) VALUES (%s)
                ON CONFLICT (thread_id) DO NOTHING
                """,
                (str(thread_id),),
            )


def get_hidden_threads() -> set[str]:
    """Retrieve all thread IDs that have been hidden/removed from the frontend."""
    with get_pool().connection() as c:
        with c.cursor() as cur:
            cur.execute("SELECT thread_id FROM hidden_threads")
            rows = cur.fetchall()
            return {r["thread_id"] if isinstance(r, dict) else r[0] for r in rows}


def get_threads(include_hidden: bool = False) -> list[str]:
    """List unique thread IDs recorded in the checkpointer, ordered by latest activity."""
    hidden = set() if include_hidden else get_hidden_threads()
    with get_pool().connection() as c:
        with c.cursor() as cur:
            cur.execute(
                """
                SELECT thread_id, MAX(checkpoint->>'ts') as latest_ts
                FROM checkpoints
                GROUP BY thread_id
                ORDER BY latest_ts DESC NULLS LAST
                """
            )
            rows = cur.fetchall()
            all_threads = [
                r["thread_id"] if isinstance(r, dict) else r[0]
                for r in rows
            ]
            return [tid for tid in all_threads if tid not in hidden]


def _extract_text_content(content) -> str:
    """Normalize message content to a safe string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, dict):
                parts.append(b.get("text", "") or str(b))
            else:
                parts.append(str(b))
        return "".join(parts)
    return str(content) if content is not None else ""


def get_thread_messages(chatbot, thread_id: str) -> list[dict]:
    """Retrieve and format all messages for a given thread, preserving turn job_results."""
    from app.agent.tools.job_listings import extract_job_results_from_tool_content

    state = chatbot.get_state({"configurable": {"thread_id": thread_id}})
    raw_messages = state.values.get("messages", []) if state and state.values else []
    formatted = []
    turn_job_results = None
    for msg in raw_messages:
        if isinstance(msg, HumanMessage):
            turn_job_results = None
            text = _extract_text_content(msg.content)
            formatted.append({"role": "user", "content": text})
        elif isinstance(msg, ToolMessage) and getattr(msg, "name", "") == "search_job_listings":
            parsed = extract_job_results_from_tool_content(_extract_text_content(msg.content))
            if parsed is not None:
                turn_job_results = parsed
        elif isinstance(msg, AIMessage) and msg.content and not getattr(msg, "tool_calls", None):
            text = _extract_text_content(msg.content)
            if text:
                entry = {"role": "assistant", "content": text}
                if turn_job_results is not None:
                    entry["job_results"] = turn_job_results
                formatted.append(entry)
                turn_job_results = None
    return formatted


def find_parent_checkpoint_for_turn(chatbot, thread_id: str, target_message_index: Optional[int] = None) -> tuple[Optional[dict], Optional[str]]:
    """Locate the checkpoint immediately before the target assistant turn (or latest user turn)
    so regenerating branches cleanly without duplicating messages in PostgreSQL.

    Returns (parent_config, prompt_text).
    """
    base_config = {"configurable": {"thread_id": thread_id}}
    current_state = chatbot.get_state(base_config)
    raw_messages = current_state.values.get("messages", []) if current_state and current_state.values else []

    # Build list of visible (user/assistant) messages with their original indices
    visible = []
    for idx, m in enumerate(raw_messages):
        if isinstance(m, HumanMessage):
            visible.append(("user", idx, _extract_text_content(m.content)))
        elif isinstance(m, AIMessage) and m.content and not getattr(m, "tool_calls", None):
            visible.append(("assistant", idx, _extract_text_content(m.content)))

    if not visible:
        return None, None

    # Find the visible assistant index to regenerate (default: last assistant message)
    if target_message_index is None or target_message_index >= len(visible):
        target_vis = next((i for i in range(len(visible) - 1, -1, -1) if visible[i][0] == "assistant"), None)
    else:
        target_vis = target_message_index

    if target_vis is None:
        # Fall back to last user message
        last_user = next((v for v in reversed(visible) if v[0] == "user"), None)
        return (None, last_user[2]) if last_user else (None, None)

    # Find the preceding user message in visible list
    user_vis = next((i for i in range(target_vis - 1, -1, -1) if visible[i][0] == "user"), None)
    if user_vis is None:
        return None, None

    prompt_text = visible[user_vis][2]
    # Number of HumanMessages that existed strictly BEFORE the target user message
    prior_human_count = sum(1 for role, _, _ in visible[:user_vis] if role == "user")

    # Walk checkpoint history (newest -> oldest) to find the latest completed state with `prior_human_count` humans
    try:
        for snapshot in chatbot.get_state_history(base_config):
            snap_msgs = snapshot.values.get("messages", []) if snapshot.values else []
            snap_humans = sum(1 for m in snap_msgs if isinstance(m, HumanMessage))
            if snap_humans == prior_human_count and (
                not snapshot.next or (prior_human_count == 0 and tuple(snapshot.next) == ("__start__",))
            ):
                return snapshot.config, prompt_text
    except Exception as exc:
        logger.warning("Could not walk checkpoint history for thread %s: %s", thread_id, exc)

    return None, prompt_text


def register_user_thread(user_id: str, thread_id: str) -> None:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO user_threads (user_id, thread_id)
                VALUES (%s, %s)
                ON CONFLICT (thread_id) DO UPDATE SET created_at = NOW()
                """,
                (str(user_id), str(thread_id)),
            )


def is_thread_owner(user_id: str, thread_id: str) -> bool:
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT COUNT(*) AS cnt FROM user_threads 
                WHERE user_id = %s AND thread_id = %s""",
                (str(user_id), str(thread_id))
            )
            row = cur.fetchone()
            return (row["cnt"] if isinstance(row, dict) else row[0]) > 0


def get_user_threads(user_id: str) -> list[str]:
    hidden = get_hidden_threads()
    with get_pool().connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT thread_id FROM user_threads 
                WHERE user_id = %s ORDER BY created_at DESC""",
                (str(user_id),)
            )
            rows = cur.fetchall()
            return [
                (r["thread_id"] if isinstance(r, dict) else r[0])
                for r in rows
                if (r["thread_id"] if isinstance(r, dict) else r[0]) not in hidden
            ]


def __getattr__(name: str):
    """Lazy backwards-compatibility exports for `pool` and `conn`."""
    if name in {"pool", "conn"}:
        return get_pool()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
