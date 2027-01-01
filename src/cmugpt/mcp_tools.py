"""Load the campus tools and apply the user's tool settings.

Every turn binds every tool that the user has not disabled, and the model
decides which ones to call. The tool list is part of the cached prompt
prefix, so a fixed list also lets the model provider reuse its cache.

Tool results are untrusted data. `tool_execution.py` marks them as untrusted
before the model sees them.
"""

import re
from collections.abc import Iterable

from langchain_core.tools import BaseTool

from .mcp_client import get_connection

# Display labels for the tool groups.
# MCP tools are named `<group>_<action>`, such as `maps_get_path`.
# A tool's group is its name prefix.
TOOL_GROUP_LABELS: dict[str, str] = {
    "maps": "CMUMaps",
    "courses": "CMUCourses",
    "eats": "CMUEats",
    "guide": "CMU Guide",
    "bus": "CMU Bus",
}

# Published tools that are not offered to the model.
# guide_refresh_index rebuilds the guide's search index for every user.
_MAINTENANCE_TOOLS = frozenset({"guide_refresh_index"})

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

    The removed tools are not bound to the model. The tools node is built from
    the same filtered list, so a call to a removed tool returns "not available".
    """
    groups = normalize_disabled_groups(disabled)
    if not groups:
        return list(tools)
    return [tool for tool in tools if tool_group(tool.name or "") not in groups]


async def load_campus_tools() -> list[BaseTool]:
    """Return the campus tools in a stable order.

    Return an empty list if no server is configured or the server cannot be
    reached. The agent then tells the user that campus lookups are unavailable.
    """
    connection = get_connection()
    if connection is None:
        return []
    published = await connection.tools()
    offered = [tool for tool in published if tool.name not in _MAINTENANCE_TOOLS]
    for tool in offered:
        tool.description = _condense_tool_description(tool.description)
    # Sort by name so that the order does not depend on the server.
    return sorted(offered, key=lambda tool: tool.name)
