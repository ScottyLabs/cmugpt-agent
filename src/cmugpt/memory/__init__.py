"""Per-user memory that persists across chats.

Facts are stored under the namespace (user_id, "facts"). Raw chat messages are
not stored, and requests without a user_id run without memory. Semantic search
requires OPENAI_API_KEY because OpenRouter has no embeddings API. Without it,
recall returns the most recent facts.

Submodules: store (the process-wide LangGraph store), facts (recall, save,
forget), tools (the remember and forget tools), extraction (background fact
extraction), and manage (list, delete, clear). This package re-exports the
public API.
"""

from .extraction import learn
from .facts import add_fact, forget, recall
from .manage import (
    clear_memory,
    delete_memory_item,
    list_facts,
    list_memory_items,
)
from .store import (
    close_store,
    ensure_store,
    is_valid_user_id,
    setup_store,
    store_is_ready,
    store_status,
)
from .tools import (
    FORGET_TOOL,
    REMEMBER_TOOL,
    build_memory_tools,
    is_internal_memory_tool,
)

__all__ = [
    "FORGET_TOOL",
    "REMEMBER_TOOL",
    "add_fact",
    "build_memory_tools",
    "clear_memory",
    "close_store",
    "delete_memory_item",
    "ensure_store",
    "forget",
    "is_internal_memory_tool",
    "is_valid_user_id",
    "learn",
    "list_facts",
    "list_memory_items",
    "recall",
    "setup_store",
    "store_is_ready",
    "store_status",
]
