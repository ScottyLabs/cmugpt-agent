"""Select tools and memory resources for each request.

Planning runs before graph execution. It selects the tool groups the query
needs and determines whether to recall memory and bind the memory tools. It
also limits how much history is sent to the model.

Planning uses pattern matching, not a model call. General conversation
therefore adds no tool schemas to the prompt.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.store.base import BaseStore

from .guards import asks_about_tools, should_require_tool
from .maps.tool import build_show_map_tool
from .mcp_tools import (
    filter_tools,
    load_mcp_tools,
    normalize_disabled_groups,
    select_tools_for_query,
)
from .memory import build_memory_tools, ensure_store
from .schema import UserInput

# Limits on the history sent to the model on every pass.
# Sixty messages are thirty exchanges.
_HISTORY_MAX_MESSAGES = 60
_HISTORY_MAX_MESSAGE_CHARS = 12_000

# Number of recent user messages scanned for relevant tool groups.
_HISTORY_HINT_TURNS = 20


_MEMORY_TOOL_RE = re.compile(
    r"\b("
    r"remember|don['\u2019]?t\s+forget|forget|delete\s+(?:my\s+)?memory|"
    r"remove\s+(?:that|this|it|my\s+memory)|what\s+do\s+you\s+remember|"
    r"what\s+do\s+you\s+know\s+about\s+me"
    r")\b",
    re.IGNORECASE,
)

_MEMORY_RECALL_RE = re.compile(
    r"\b("
    r"my|me|for\s+me|i['\u2019]?m|im|i\s+am|i\s+have|i\s+need|i\s+prefer|"
    r"i\s+(?:like|love|enjoy|hate|dislike|want|wish|told|said|mentioned)|"
    r"(?:do|did|can|could|would|should|have|am|was)\s+i|"
    r"preference|prefer|allerg|diet|vegetarian|vegan|major|minor|class|"
    r"favorite|favourite|schedule|recommend|suggest|where\s+should|"
    r"what\s+should|about\s+me|know\s+me|remember\s+(?:about\s+)?me|"
    r"based\s+on\s+(?:what|anything)\s+you\s+(?:know|remember)|"
    r"what\s+do\s+you\s+remember|what\s+do\s+you\s+know\s+about\s+me"
    r")\b",
    re.IGNORECASE,
)


def helper_messages(query: str) -> list[dict[str, Any]]:
    """Build a single-message history for the guard helpers."""
    return [{"role": "user", "content": query}]


# Number of recent user messages checked for campus data keywords.
# A follow-up such as "what about Wean?" rarely repeats one.
_HISTORY_GATE_TURNS = 4


def needs_data_tools(
    query: str,
    message_history: list[dict[str, str]] | None = None,
) -> bool:
    """Return whether the current turn requires MCP tools.

    Also check recent user messages so follow-up questions keep their tools.
    """
    if asks_about_tools(query):
        return True
    if should_require_tool(helper_messages(query)):
        return True
    recent_user_turns = [
        turn.get("content", "")
        for turn in (message_history or [])
        if turn.get("role") == "user" and isinstance(turn.get("content"), str)
    ][-_HISTORY_GATE_TURNS:]
    return any(should_require_tool(helper_messages(text)) for text in recent_user_turns)


# Number of recent messages checked for memory-related phrasing.
_MEMORY_CONTEXT_TURNS = 5


def _recent_history_texts(
    message_history: list[dict[str, str]] | None,
) -> list[str]:
    """Return the text of the most recent messages."""
    if not message_history:
        return []
    return [
        turn["content"]
        for turn in message_history[-_MEMORY_CONTEXT_TURNS:]
        if isinstance(turn.get("content"), str)
    ]


def needs_memory_tools(query: str, history_texts: list[str] | None = None) -> bool:
    """Return whether the turn needs the remember and forget tools."""
    if _MEMORY_TOOL_RE.search(query):
        return True
    return any(_MEMORY_TOOL_RE.search(text) for text in history_texts or [])


def needs_memory_recall(query: str, history_texts: list[str] | None = None) -> bool:
    """Return whether recalled memory is likely to affect the answer."""
    if _MEMORY_RECALL_RE.search(query):
        return True
    return any(_MEMORY_RECALL_RE.search(text) for text in history_texts or [])


def _cap_history_text(content: str) -> str:
    """Truncate a history message to the maximum length."""
    if len(content) <= _HISTORY_MAX_MESSAGE_CHARS:
        return content
    # Keep the start of the message, which usually holds what follow-ups refer to.
    return content[:_HISTORY_MAX_MESSAGE_CHARS] + "\n[earlier turn truncated]"


def sanitize_history(
    message_history: list[dict[str, str]] | None,
) -> list[AnyMessage]:
    """Convert client-supplied history to LangChain messages.

    Keep only `user` and `assistant` messages. Client-supplied `system` and
    `tool` messages could inject instructions.
    """
    if not message_history:
        return []
    out: list[AnyMessage] = []
    for turn in message_history[-_HISTORY_MAX_MESSAGES:]:
        role = turn.get("role")
        content = turn.get("content")
        if not isinstance(content, str):
            continue
        if role == "user":
            out.append(HumanMessage(content=_cap_history_text(content)))
        elif role == "assistant":
            out.append(AIMessage(content=_cap_history_text(content)))
    return out


def _history_hint_texts(
    message_history: list[dict[str, str]] | None,
) -> list[str]:
    """Return recent user messages for tool-group selection.

    Assistant messages are excluded because they repeat tool data and would
    match every group.
    """
    if not message_history:
        return []
    texts = [
        turn["content"]
        for turn in message_history
        if turn.get("role") == "user" and isinstance(turn.get("content"), str)
    ]
    return texts[-_HISTORY_HINT_TURNS:]


async def prepare_tools_and_store(
    user_input: UserInput,
    disabled_tools: list[str] | None,
    message_history: list[dict[str, str]] | None,
) -> tuple[list[BaseTool], BaseStore | None, bool, bool]:
    """Plan the turn and prepare the tools and memory store it needs.

    General conversation skips MCP discovery and store setup. Disabled tool
    groups are removed before tools are selected for the query. Memory tools
    are added last and are not affected by tool toggles.

    Return the tools to bind, the memory store (or None), whether to recall
    memory, and whether maps are enabled.
    """
    query = user_input.query
    user_id = user_input.user_id

    # Decide what the turn needs from the query and recent history.
    wants_data_tools = needs_data_tools(query, message_history)
    recent_texts = _recent_history_texts(message_history)
    wants_memory_tools = bool(user_id) and needs_memory_tools(query, recent_texts)
    recall_enabled = bool(user_id) and needs_memory_recall(query, recent_texts)
    maps_enabled = "maps" not in normalize_disabled_groups(disabled_tools)

    tools: list[BaseTool] = []
    if wants_data_tools:
        # Exclude disabled tool groups before narrowing by query.
        mcp_tools = filter_tools(await load_mcp_tools(), disabled_tools)
        tools.extend(
            select_tools_for_query(
                mcp_tools, query, _history_hint_texts(message_history)
            )
        )
    if maps_enabled:
        # Bind the local map tool whenever maps are enabled.
        # The model decides whether to include a map, without keyword matching.
        tools.append(build_show_map_tool())

    # Open the memory store only when recall or the memory tools need it.
    store: BaseStore | None = None
    if recall_enabled or wants_memory_tools:
        store = await ensure_store()

    if user_id and wants_memory_tools and store is not None:
        tools = [*tools, *build_memory_tools(store, user_id)]

    return tools, store, recall_enabled, maps_enabled
