from app.agent.tools.rag_tools import search_knowledge_base
from app.agent.tools.memory_tools import save_user_memory, recall_user_memories
from app.agent.tools.web_tools import (
    browse_webpage,
    evaluate_github_profile,
    scrape_web_content,
    search_job_listings,
    search_latest_news,
)

# Default toolset available to the agent
tools = [
    search_knowledge_base,
    save_user_memory,
    recall_user_memories,
    search_job_listings,
    search_latest_news,
    browse_webpage,
    scrape_web_content,
    evaluate_github_profile,
]

__all__ = [
    "tools",
    "search_knowledge_base",
    "save_user_memory",
    "recall_user_memories",
    "search_job_listings",
    "search_latest_news",
    "browse_webpage",
    "scrape_web_content",
    "evaluate_github_profile",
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
