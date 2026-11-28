"""Discover and select MCP tools.

Tools are loaded through langchain-mcp-adapters. Each tool opens its own
streamable HTTP session when invoked, so no session outlives a graph run. Tool
results are untrusted data, and `graph.py` marks them as untrusted before the
model sees them.

Tools are grouped by service. `filter_tools` removes the groups a user has
disabled in the Surface. `select_tools_for_query` keeps the groups relevant to
the query, which limits the tool schemas sent on each model pass.
"""

import asyncio
import logging
import re
import time
from collections.abc import Iterable

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from .guards import CMU_DATA_RE
from .settings import get_settings

logger = logging.getLogger(__name__)

_SERVER_NAME = "cmu"

# Display labels for the tool groups.
# MCP tools are named `<group>_<action>`, such as `maps_get_path`.
# A tool's group is its name prefix.
TOOL_GROUP_LABELS: dict[str, str] = {
    "maps": "CMUMaps",
    "courses": "CMUCourses",
    "eats": "CMUEats",
    "guide": "CMU Guide",
}

# Keywords that indicate which tool groups a query needs.
_GROUP_HINT_RES: dict[str, re.Pattern[str]] = {
    "eats": re.compile(
        r"\b("
        r"din(?:e|es|ing)|food|eat(?:s|ing|ery|eries)?|hungry|breakfast|"
        r"lunch|dinner|brunch|coffee|cafes?|snacks?|menus?|cuisine|pizza|"
        r"restaurants?|meals?|drinks?|boba|dessert"
        r")\b",
        re.IGNORECASE,
    ),
    "courses": re.compile(
        r"\b("
        r"courses?|class(?:es)?|prereq\w*|requisites?|professors?|"
        r"instructors?|units?|gen(?:\s|-)?eds?|syllabus|semester|schedules?|"
        r"lectures?|recitations?|\d{2}-\d{3}"
        r")\b",
        re.IGNORECASE,
    ),
    "maps": re.compile(
        r"\b("
        r"where|maps?|directions?|routes?|paths?|walk\w*|navigat\w*|"
        r"buildings?|located|locations?|distance|near(?:by|est)?|closest|"
        r"get\s+to|go\s+to|from"
        r")\b",
        re.IGNORECASE,
    ),
    "guide": re.compile(
        r"\b("
        r"dorms?|housing|meal\s+plans?|leave\s+of\s+absence|transfer\w*|"
        r"majors?|minors?|accommodations?|advisors?|advising|polic(?:y|ies)|"
        r"guide|handbook|orientation|registration|enroll\w*|insurance|"
        r"shuttle|bus"
        r")\b",
        re.IGNORECASE,
    ),
}

# Match the Returns paragraph and Markdown boilerplate in tool descriptions.
# The Args block is kept because it documents the parameters.
_RETURNS_PARAGRAPH_RE = re.compile(r"\n\s*Returns[^\n]*(?:\n(?!\s*Args:)[^\n]*)*")
_MARKDOWN_BOILERPLATE_RE = re.compile(r"\s*formatted as clean markdown", re.IGNORECASE)


def _condense_tool_description(description: str | None) -> str:
    """Shorten an MCP tool description to reduce prompt size."""
    if not description:
        return ""
    condensed = _RETURNS_PARAGRAPH_RE.sub("", description)
    condensed = _MARKDOWN_BOILERPLATE_RE.sub("", condensed)
    return re.sub(r"\n{3,}", "\n\n", condensed).strip()


def select_tools_for_query(
    tools: list[BaseTool],
    query: str,
    history_texts: Iterable[str] | None = None,
) -> list[BaseTool]:
    """Return the tools in the groups relevant to the query.

    Match tool groups against the query. If none match, use earlier user
    messages so that follow-up questions keep the groups the conversation was
    using.

    When no group matches, keep every tool if the text mentions campus data and
    only the guide group otherwise. Tools without a group are always kept.
    """
    # Match groups against the query, then against earlier user messages.
    matched = {
        group for group, hint in _GROUP_HINT_RES.items() if hint.search(query or "")
    }
    if not matched:
        for text in history_texts or []:
            matched.update(
                group
                for group, hint in _GROUP_HINT_RES.items()
                if isinstance(text, str) and hint.search(text)
            )
    if not matched:
        # Without a group match, keep every tool for campus-related text.
        # Otherwise, keep only the guide group.
        texts = [query or "", *[t for t in history_texts or [] if isinstance(t, str)]]
        if any(CMU_DATA_RE.search(text) for text in texts):
            return list(tools)
        matched = {"guide"}
    return [
        tool
        for tool in tools
        if (group := tool_group(tool.name or "")) is None or group in matched
    ]


def tool_group(tool_name: str) -> str | None:
    """Return the group `tool_name` belongs to, or None when it has no group."""
    for group in TOOL_GROUP_LABELS:
        if tool_name.startswith(f"{group}_"):
            return group
    return None


def normalize_disabled_groups(disabled: Iterable[str] | None) -> set[str]:
    """Convert client-supplied group names to known group keys.

    Accept the ids the Surface sends (`maps`) and the labels it displays
    (`CMUMaps`). Ignore unrecognized entries.
    """
    if not disabled:
        return set()
    groups: set[str] = set()
    for raw in disabled:
        if not isinstance(raw, str):
            continue
        candidate = raw.strip().lower().removeprefix("cmu").strip("_- ")
        if candidate in TOOL_GROUP_LABELS:
            groups.add(candidate)
    return groups


def disabled_group_labels(disabled: Iterable[str] | None) -> list[str]:
    """Return the display labels of the disabled groups in a stable order."""
    groups = normalize_disabled_groups(disabled)
    return [label for group, label in TOOL_GROUP_LABELS.items() if group in groups]


def filter_tools(
    tools: list[BaseTool],
    disabled: Iterable[str] | None,
) -> list[BaseTool]:
    """Remove the tools that belong to disabled groups.

    The removed tools are left out of the prompt catalog and are not bound to
    the model. The tools node is built from the same filtered list, so a call
    to a removed tool returns "not available".
    """
    groups = normalize_disabled_groups(disabled)
    if not groups:
        return list(tools)
    return [tool for tool in tools if tool_group(tool.name or "") not in groups]


# Cache discovered tools to avoid repeated discovery requests.
# Each invocation opens a separate session.
# Cache failures briefly to avoid querying an unreachable server on every request.
_CACHE_TTL_SECONDS = 60.0
_FAILURE_TTL_SECONDS = 15.0

# (server url, monotonic expiry, tools)
_cache: tuple[str, float, list[BaseTool]] | None = None
_cache_lock = asyncio.Lock()


def _server_url() -> str:
    """Return the configured MCP server URL."""
    # Read the setting on each call so environment changes take effect.
    return get_settings().mcp_server_url


def _build_client(url: str) -> MultiServerMCPClient:
    """Create an MCP client for the server at `url`."""
    return MultiServerMCPClient(
        {
            _SERVER_NAME: {
                "url": url,
                "transport": "streamable_http",
            }
        }
    )


async def load_mcp_tools() -> list[BaseTool]:
    """Return the tools published by the configured MCP server.

    Cache discovery results for a short time. Return an empty list if no server
    is configured or discovery fails. The agent continues without MCP tools in
    that case.
    """
    global _cache
    url = _server_url()
    if not url:
        return []

    # Return cached tools while the cache entry is valid.
    cached = _cache
    if cached and cached[0] == url and cached[1] > time.monotonic():
        return cached[2]

    async with _cache_lock:
        # Check again inside the lock in case another request refreshed the cache.
        cached = _cache
        if cached and cached[0] == url and cached[1] > time.monotonic():
            return cached[2]
        try:
            tools = await _build_client(url).get_tools()
            # Shorten descriptions once, before the tools are cached and bound.
            for tool in tools:
                tool.description = _condense_tool_description(tool.description)
            ttl = _CACHE_TTL_SECONDS
        except Exception:
            # Continue without tools when the MCP server is unavailable.
            logger.warning("MCP tool discovery failed for %s", url, exc_info=True)
            tools = []
            ttl = _FAILURE_TTL_SECONDS
        _cache = (url, time.monotonic() + ttl, tools)
        return tools
