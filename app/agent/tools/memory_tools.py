from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from app.memory.ltm import ltm_store

@tool
def save_user_memory(fact: str, config: RunnableConfig) -> str:
    """Save a durable user career preference or target role to long-term memory."""
    user_id = config.get('configurable', {}).get("user_id", "default_user")
    result = ltm_store.add_memory(fact, user_id=user_id)
    mem_id = result.get("id")
    action = result.get("action")

    if not mem_id:
        return "Failed to save memory: empty content."

    if action == "exact_duplicate":
        return f"Preference already recorded in long-term memory: '{fact}'"
    elif action == "updated":
        return f"Updated existing long-term memory preference to: '{fact}'"
    return f"Saved new fact to long-term memory: '{fact}'"

@tool
def recall_user_memories(topic: str, config: RunnableConfig) -> str:
    """Search older long-term memories for this user when needed."""
    user_id = config.get("configurable", {}).get("user_id", "default_user")
    memories = ltm_store.search_memories(topic, user_id=user_id)
    if not memories:
        return "No relevant long-term memories found for this topic."
    return "\n".join(f"- {m}" for m in memories)
