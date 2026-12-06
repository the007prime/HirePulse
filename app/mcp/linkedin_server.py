"""Standalone LinkedIn Job Search MCP server (streamable-http & stdio)."""
from __future__ import annotations

import argparse
import hmac
import os
from typing import Literal

from mcp.server.mcpserver import MCPServer

from app.agent.guardrails import is_valid_job_search_query
from app.agent.tools.scraper import scrape_url, validate_public_url
from app.config import (
    LINKEDIN_MCP_AUTH_TOKEN,
    LINKEDIN_MCP_HOST,
    LINKEDIN_MCP_PORT,
    LINKEDIN_MCP_TRANSPORT,
    SCRAPE_MAX_CHARS,
)
from app.mcp.job_providers import _safe_limit, format_jobs_markdown, search_jobs

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

mcp = MCPServer(
    name="hirepulse-linkedin-jobs",
    instructions=(
        "Search public job listings (via JSearch, SerpApi Google Jobs, and public LinkedIn search) "
        "and extract details from public job posting URLs."
    ),
)


class _BearerAuthMiddleware:
    """Require Authorization: Bearer <token> when LINKEDIN_MCP_AUTH_TOKEN is configured."""

    def __init__(self, app, token: str):
        self.app = app
        self.expected = f"Bearer {token}"

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.lower(): v for k, v in scope.get("headers") or []}
            provided = headers.get(b"authorization", b"").decode("latin-1")
            if not hmac.compare_digest(provided, self.expected):
                await send({
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [(b"content-type", b"application/json")],
                })
                await send({"type": "http.response.body", "body": b'{"error":"Unauthorized"}'})
                return
        await self.app(scope, receive, send)


def build_http_app(host: str = LINKEDIN_MCP_HOST, auth_token: str | None = None):
    """Build the StreamableHTTP Starlette app, enforcing bearer auth if configured."""
    token = (auth_token if auth_token is not None else (os.getenv("LINKEDIN_MCP_AUTH_TOKEN") or LINKEDIN_MCP_AUTH_TOKEN) or "").strip()
    if host not in LOOPBACK_HOSTS and not token:
        raise ValueError(
            f"Refusing to bind streamable-http MCP server to non-loopback host '{host}' without LINKEDIN_MCP_AUTH_TOKEN."
        )
    app = mcp.streamable_http_app(streamable_http_path="/mcp", host=host)
    return _BearerAuthMiddleware(app, token) if token else app


@mcp.tool()
def search_linkedin_jobs(
    query: str,
    location: str = "",
    remote_only: bool = False,
    experience_level: str = "",
    limit: int = 5,
    preferred_source: str = "auto",
) -> str:
    """Search for job openings matching a role, skills, and optional location.

    Runs the 3-tier waterfall (JSearch -> SerpApi Google Jobs -> public LinkedIn web search)
    and returns formatted listings with verified apply links.
    """
    clean_query = (query or "").strip()
    clean_location = (location or "").strip()
    clean_exp = (experience_level or "").strip()
    if not clean_query:
        return "Job search query cannot be empty."
    if not is_valid_job_search_query(clean_query, clean_location, clean_exp):
        return "Tool Guardrail Refusal: 'search_linkedin_jobs' is restricted to bounded career and job-search queries."

    result = search_jobs(
        query=clean_query,
        location=clean_location,
        remote_only=remote_only,
        experience_level=clean_exp,
        limit=_safe_limit(limit, default=5, max_limit=10),
        preferred_source=preferred_source,
    )
    return format_jobs_markdown(clean_query, result)


@mcp.tool()
def get_linkedin_job_details(job_url: str) -> str:
    """Fetch and extract the full description and requirements from a public job posting URL."""
    clean_url = (job_url or "").strip()
    is_valid, msg_or_url = validate_public_url(clean_url)
    if not is_valid:
        return msg_or_url

    result = scrape_url(
        msg_or_url,
        focus_query="job description requirements responsibilities qualifications skills salary",
        max_chars=SCRAPE_MAX_CHARS,
    )
    if not result.ok:
        return (
            f"Could not extract full job details from {msg_or_url} "
            f"({result.error or 'page blocked or requires sign-in'}). "
            f"Use the apply link directly or rely on the job search summary."
        )

    title_line = f"**Title**: {result.title}\n" if result.title else ""
    trunc_note = "\n\n*(Content truncated for length)*" if result.truncated else ""
    return (
        f"### Job Posting Details (untrusted reference data)\n"
        f"{title_line}"
        f"**Apply / Source Link**: [{result.url}]({result.url})\n"
        f"**Extraction Method**: `{result.method}`\n\n"
        f"{result.content}{trunc_note}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="HirePulse LinkedIn Job Search MCP Server")
    parser.add_argument(
        "--transport",
        choices=("streamable-http", "stdio"),
        default=LINKEDIN_MCP_TRANSPORT if LINKEDIN_MCP_TRANSPORT in ("streamable-http", "stdio") else "streamable-http",
        help="MCP transport mode (default: streamable-http)",
    )
    parser.add_argument("--host", default=LINKEDIN_MCP_HOST, help="Bind host for streamable-http")
    parser.add_argument("--port", type=int, default=LINKEDIN_MCP_PORT, help="Bind port for streamable-http")
    args = parser.parse_args()

    transport: Literal["streamable-http", "stdio"] = args.transport
    if transport == "streamable-http":
        import uvicorn

        app = build_http_app(host=args.host)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
