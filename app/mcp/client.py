"""Sync-safe MCP client bridge and LangChain tool wrappers for LinkedIn job search."""
from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import os
import sys
from typing import Any, Dict, List

import httpx2
from langchain_core.tools import tool
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

from app.agent.guardrails import is_valid_job_search_query
from app.config import LINKEDIN_MCP_AUTH_TOKEN, LINKEDIN_MCP_TRANSPORT, LINKEDIN_MCP_URL
from app.mcp.job_providers import _safe_limit

logger = logging.getLogger(__name__)


def _extract_mcp_text(result: Any) -> str:
    """Convert an MCP CallToolResult into a clean string for LangGraph."""
    parts: List[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text:
            parts.append(text)
        elif isinstance(item, dict) and item.get("text"):
            parts.append(str(item["text"]))
        elif isinstance(item, str) and item:
            parts.append(item)
    joined = "\n".join(parts).strip()
    if getattr(result, "isError", False):
        return joined or "LinkedIn MCP tool returned an error."
    return joined or "LinkedIn MCP tool returned no output."


async def _invoke_mcp_async(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Connect to the configured LinkedIn MCP transport and execute one tool call."""
    transport = (os.getenv("LINKEDIN_MCP_TRANSPORT") or LINKEDIN_MCP_TRANSPORT or "streamable-http").strip().lower()
    url = (os.getenv("LINKEDIN_MCP_URL") or LINKEDIN_MCP_URL or "http://127.0.0.1:8001/mcp").strip()
    token = (os.getenv("LINKEDIN_MCP_AUTH_TOKEN") or LINKEDIN_MCP_AUTH_TOKEN or "").strip()

    if transport == "stdio":
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "app.mcp.linkedin_server", "--transport", "stdio"],
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                return _extract_mcp_text(result)

    headers = {"Authorization": f"Bearer {token}"} if token else None
    if headers:
        async with httpx2.AsyncClient(headers=headers, timeout=30.0) as http_client:
            async with streamable_http_client(url, http_client=http_client) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments)
                    return _extract_mcp_text(result)

    async with streamable_http_client(url) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)
            return _extract_mcp_text(result)


def _run_coro_sync(coro) -> str:
    """Run an async coroutine safely from synchronous LangGraph worker threads."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # A loop is already active on this thread; offload to a worker thread so asyncio.run works cleanly.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def call_linkedin_mcp_tool(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Invoke a tool on the LinkedIn MCP server and handle transport errors gracefully."""
    transport = (os.getenv("LINKEDIN_MCP_TRANSPORT") or LINKEDIN_MCP_TRANSPORT or "streamable-http").strip().lower()
    url = (os.getenv("LINKEDIN_MCP_URL") or LINKEDIN_MCP_URL or "http://127.0.0.1:8001/mcp").strip()
    try:
        return _run_coro_sync(_invoke_mcp_async(tool_name, arguments))
    except Exception as exc:
        logger.warning("LinkedIn MCP call '%s' failed (%s) url=%s: %s", tool_name, type(exc).__name__, url, exc)
        if transport == "stdio":
            return f"LinkedIn MCP tool '{tool_name}' is currently unavailable."
        return "LinkedIn MCP server is currently unreachable. Make sure the MCP service is running and try again."


@tool
def search_linkedin_jobs(
    query: str,
    location: str = "",
    remote_only: bool = False,
    experience_level: str = "",
    limit: int = 5,
    preferred_source: str = "auto",
) -> str:
    """Search for job openings matching a role, skills, and optional location via the LinkedIn MCP server.

    Uses the 3-tier waterfall (JSearch -> SerpApi Google Jobs -> public LinkedIn web search)
    and returns formatted listings with verified apply links.
    """
    clean_query = (query or "").strip()
    clean_location = (location or "").strip()
    clean_exp = (experience_level or "").strip()
    if not clean_query:
        return "Job search query cannot be empty."
    if not is_valid_job_search_query(clean_query, clean_location, clean_exp):
        return "Tool Guardrail Refusal: 'search_linkedin_jobs' is restricted to bounded career and job-search queries."

    return call_linkedin_mcp_tool(
        "search_linkedin_jobs",
        {
            "query": clean_query,
            "location": clean_location,
            "remote_only": bool(remote_only),
            "experience_level": clean_exp,
            "limit": _safe_limit(limit, default=5, max_limit=10),
            "preferred_source": (preferred_source or "auto").strip().lower(),
        },
    )


@tool
def get_linkedin_job_details(job_url: str) -> str:
    """Fetch full job requirements and details from a public LinkedIn or job posting URL via the LinkedIn MCP server."""
    clean_url = (job_url or "").strip()
    if not clean_url:
        return "Please provide a valid public job posting URL."

    return call_linkedin_mcp_tool(
        "get_linkedin_job_details",
        {"job_url": clean_url},
    )
