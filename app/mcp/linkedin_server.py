"""Standalone LinkedIn Job Search MCP server (streamable-http & stdio)."""
from __future__ import annotations

import argparse
from typing import Literal

from mcp.server.mcpserver import MCPServer

from app.agent.guardrails import is_valid_job_search_query
from app.agent.tools.scraper import scrape_url, validate_public_url
from app.config import (
    LINKEDIN_MCP_HOST,
    LINKEDIN_MCP_PORT,
    LINKEDIN_MCP_TRANSPORT,
    SCRAPE_MAX_CHARS,
)
from app.mcp.job_providers import format_jobs_markdown, search_jobs

mcp = MCPServer(
    name="hirepulse-linkedin-jobs",
    instructions=(
        "Search public job listings (via JSearch, SerpApi Google Jobs, and public LinkedIn search) "
        "and extract details from public job posting URLs."
    ),
)


@mcp.tool()
def search_linkedin_jobs(
    query: str,
    location: str = "",
    remote_only: bool = False,
    experience_level: str = "",
    limit: int = 8,
    preferred_source: str = "auto",
) -> str:
    """Search for job openings matching a role, skills, and optional location.

    Runs the 3-tier waterfall (JSearch -> SerpApi Google Jobs -> public LinkedIn web search)
    and returns formatted listings with verified apply links.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return "Job search query cannot be empty."
    if not is_valid_job_search_query(clean_query):
        return "Tool Guardrail Refusal: 'search_linkedin_jobs' is restricted to career and job-search queries."

    result = search_jobs(
        query=clean_query,
        location=location,
        remote_only=remote_only,
        experience_level=experience_level,
        limit=limit,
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
        mcp.run(
            transport="streamable-http",
            host=args.host,
            port=args.port,
            streamable_http_path="/mcp",
        )
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
