"""Lazy package exports to avoid eager database/LLM initialization on submodule imports."""
import importlib
from typing import Any

_EXPORTS = {
    "Chatnode": ("app.agent.graph", "Chatnode"),
    "chatbot": ("app.agent.graph", "chatbot"),
    "get_thread_messages": ("app.agent.graph", "get_thread_messages"),
    "graph": ("app.agent.graph", "graph"),
    "model": ("app.agent.graph", "model"),
    "model_with_tools": ("app.agent.graph", "model_with_tools"),
    "SYSTEM_PROMPT": ("app.agent.prompts", "SYSTEM_PROMPT"),
    "build_system_prompt": ("app.agent.prompts", "build_system_prompt"),
    "tools": ("app.agent.tools", "tools"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
