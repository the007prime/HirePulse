"""Lazy tool exports so standalone MCP/scraper modules import without RAG/DB init."""
import importlib
from typing import Any

_EXPORTS = {
    "search_knowledge_base": ("app.agent.tools.rag_tools", "search_knowledge_base"),
    "save_user_memory": ("app.agent.tools.memory_tools", "save_user_memory"),
    "recall_user_memories": ("app.agent.tools.memory_tools", "recall_user_memories"),
    "search_linkedin_jobs": ("app.mcp.client", "search_linkedin_jobs"),
    "get_linkedin_job_details": ("app.mcp.client", "get_linkedin_job_details"),
    "search_job_listings": ("app.agent.tools.web_tools", "search_job_listings"),
    "search_latest_news": ("app.agent.tools.web_tools", "search_latest_news"),
    "browse_webpage": ("app.agent.tools.web_tools", "browse_webpage"),
    "scrape_web_content": ("app.agent.tools.web_tools", "scrape_web_content"),
    "evaluate_github_profile": ("app.agent.tools.web_tools", "evaluate_github_profile"),
}

__all__ = [
    "tools",
    *_EXPORTS.keys(),
]


def __getattr__(name: str) -> Any:
    if name == "tools":
        loaded = [__getattr__(tool_name) for tool_name in _EXPORTS]
        globals()["tools"] = loaded
        return loaded
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
