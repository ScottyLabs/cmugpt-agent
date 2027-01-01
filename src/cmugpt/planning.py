"""Prepare the tools, memory, and history for each request.

Every turn binds the same tools, apart from the groups the user has disabled.
The model decides which ones it needs, so a question does not have to contain
particular words to reach the campus data.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.store.base import BaseStore

from .maps.tool import build_show_map_tool
from .mcp_tools import (
    filter_tools,
    load_campus_tools,
    normalize_disabled_groups,
)
from .memory import build_memory_tools, ensure_store, is_valid_user_id, recall
from .schema import UserInput

logger = logging.getLogger(__name__)

# Limits on the history sent to the model on every pass.
# Forty messages are twenty exchanges.
_HISTORY_MAX_MESSAGES = 40
_HISTORY_MAX_MESSAGE_CHARS = 8_000
# About 15,000 tokens. Older messages are dropped first.
_HISTORY_MAX_TOTAL_CHARS = 60_000

# Maximum time to open the memory store or recall facts, in seconds.
# The answer continues without memory after this time.
_MEMORY_TIMEOUT_SECONDS = 3.0

_CAMPUS_TIME_ZONE = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class TurnPlan:
    """The resources one request uses."""

    tools: list[BaseTool]
    # Memory store, or None if the request has no user or memory is unavailable.
    store: BaseStore | None
    # Whether the MCP tools are available. False during an MCP outage.
    campus_data_available: bool


async def _open_store(user_id: str | None) -> BaseStore | None:
    """Return the memory store, or None if it is not needed or not available."""
    if not is_valid_user_id(user_id):
        return None
    try:
        async with asyncio.timeout(_MEMORY_TIMEOUT_SECONDS):
            return await ensure_store()
    except Exception:
        logger.warning("memory is unavailable for this turn", exc_info=True)
        return None


async def plan_turn(
    user_input: UserInput, disabled_tools: list[str] | None
) -> TurnPlan:
    """Load the tools and open the memory store for a request.

    Disabled tool groups are removed. Memory tools are bound whenever the
    request names a user and are not affected by the tool settings.
    """
    published, store = await asyncio.gather(
        load_campus_tools(), _open_store(user_input.user_id)
    )
    tools = filter_tools(published, disabled_tools)
    if "maps" not in normalize_disabled_groups(disabled_tools):
        tools.append(build_show_map_tool())
    if store is not None and user_input.user_id:
        tools.extend(build_memory_tools(store, user_input.user_id))
    return TurnPlan(
        tools,
        store,
        campus_data_available=bool(published),
    )


def sanitize_history(
    message_history: list[dict[str, str]] | None,
) -> list[AnyMessage]:
    """Convert client-supplied history to LangChain messages.

    Keep the most recent messages that fit the limits. Keep only `user` and
    `assistant` messages, because client-supplied `system` and `tool` messages
    could inject instructions.
    """
    kept: list[AnyMessage] = []
    remaining = _HISTORY_MAX_TOTAL_CHARS
    for turn in reversed(message_history or []):
        role, content = turn.get("role"), turn.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        # Keep the start of a long message, which usually has what follow-ups refer to.
        if len(content) > _HISTORY_MAX_MESSAGE_CHARS:
            content = content[:_HISTORY_MAX_MESSAGE_CHARS] + "\n[message truncated]"
        remaining -= len(content)
        if remaining < 0 or len(kept) == _HISTORY_MAX_MESSAGES:
            break
        message = HumanMessage if role == "user" else AIMessage
        kept.append(message(content=content))
    return kept[::-1]


async def _recall(store: BaseStore | None, user_id: str | None, query: str) -> str:
    """Return the user's memory, or an empty string if it is not available."""
    if store is None or not user_id:
        return ""
    try:
        async with asyncio.timeout(_MEMORY_TIMEOUT_SECONDS):
            return await recall(store, user_id, query)
    except TimeoutError:
        logger.warning("memory recall timed out")
        return ""


async def build_turn_context(
    store: BaseStore | None,
    user_id: str | None,
    query: str,
    *,
    now: datetime | None = None,
) -> str:
    """Return a message with the date and the user's memory.

    They are kept out of the system prompt so that the prompt stays identical
    between requests and the model provider can reuse its cache.
    """
    memory = await _recall(store, user_id, query)
    local = (now or datetime.now(_CAMPUS_TIME_ZONE)).astimezone(_CAMPUS_TIME_ZONE)
    date = (
        "## Context for this turn\n"
        f"Current date and time in Pittsburgh: {local:%A, %B %-d, %Y, %-I:%M %p}."
    )
    return "\n\n".join(part for part in (date, memory) if part)
