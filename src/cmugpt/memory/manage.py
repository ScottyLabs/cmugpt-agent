"""List, delete, and clear operations for the Surface's memory manager.

Search uses a case-insensitive substring match rather than a semantic query, so
results are predictable and need no embedding call.
"""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from langgraph.store.base import BaseStore, Item, SearchItem

from .facts import MAX_FACTS
from .store import EPISODES, FACTS, is_valid_user_id, item_text, search

MemoryType = Literal["learned", "remembered"]


async def list_facts(
    store: BaseStore, user_id: str, limit: int = 100
) -> list[dict[str, Any]]:
    """Return the user's stored facts with their ids."""
    items = await search(
        store,
        (user_id, FACTS),
        None,
        limit,
        suppress_errors=False,
    )
    return [{"id": item.key, **item.value} for item in items]


def _memory_type(item: Item) -> MemoryType:
    """Classify a fact as learned (extracted) or remembered (explicitly saved)."""
    return "learned" if item.value.get("source") == "extraction" else "remembered"


def _memory_item(item: SearchItem) -> dict[str, Any]:
    """Convert a stored item to the shape the memory manager displays."""
    created_at = item.value.get("created_at") or item.value.get("ts")
    if not created_at:
        created_at = item.created_at.isoformat()
    return {
        "id": item.key,
        "type": _memory_type(item),
        "text": item_text(item),
        "created_at": str(created_at),
    }


async def list_memory_items(
    store: BaseStore,
    user_id: str,
    *,
    query: str | None = None,
    memory_type: MemoryType | None = None,
    limit: int = 200,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """List a user's facts, optionally filtered by type and a substring query.

    Return the requested page, newest first, and the total number of matching
    facts.
    """
    if not is_valid_user_id(user_id):
        return [], 0
    # Load the user's facts, then filter them by type and search text.
    batch = await search(
        store,
        (user_id, FACTS),
        None,
        MAX_FACTS,
        suppress_errors=False,
    )
    items = [_memory_item(item) for item in batch if item_text(item)]
    if memory_type is not None:
        items = [item for item in items if item["type"] == memory_type]
    needle = (query or "").strip().casefold()
    if needle:
        items = [item for item in items if needle in str(item["text"]).casefold()]
    # Sort newest first and return the requested page.
    items.sort(key=lambda item: str(item["created_at"]), reverse=True)
    total = len(items)
    return items[offset : offset + limit], total


async def delete_memory_item(
    store: BaseStore,
    user_id: str,
    memory_type: MemoryType,
    item_id: str,
) -> bool:
    """Delete one fact and return whether it existed with the given type."""
    if not is_valid_user_id(user_id):
        return False
    namespace = (user_id, FACTS)
    existing = await store.aget(namespace, item_id)
    if existing is None or _memory_type(existing) != memory_type:
        return False
    await store.adelete(namespace, item_id)
    return True


async def clear_memory(store: BaseStore, user_id: str) -> int:
    """Delete all of a user's facts and any legacy raw chat entries.

    Return the number of items removed.
    """
    removed = 0
    for suffix in (FACTS, EPISODES):
        namespace = (user_id, suffix)
        # Delete in batches until the namespace is empty.
        while True:
            batch = await search(
                store,
                namespace,
                None,
                500,
                suppress_errors=False,
            )
            if not batch:
                break
            await asyncio.gather(
                *(store.adelete(namespace, item.key) for item in batch)
            )
            removed += len(batch)
    return removed
