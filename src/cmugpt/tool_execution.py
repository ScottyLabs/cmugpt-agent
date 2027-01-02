"""Run the tool calls that the model requested.

Data tools run concurrently, because a question with several parts often needs
several lookups. Memory tools run one after another in the requested order,
because the result of one can affect the next.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import ToolCall, ToolMessage
from langchain_core.tools import BaseTool, ToolException

from . import tool_cache
from .guards import strip_block_markers
from .knowledge import PageReadError
from .maps.inference import SHOW_MAP_TOOL_NAME
from .memory import FORGET_TOOL, is_internal_memory_tool
from .prompts import is_routing_tool

logger = logging.getLogger(__name__)

# Maximum time for one tool call, in seconds.
TOOL_TIMEOUT_SECONDS = 15.0
# Maximum number of data tools that run at the same time in one turn.
_MAX_CONCURRENT_TOOLS = 6

# Maximum number of characters retained from each tool result.
# Tool results are included in subsequent model calls, so the cap limits input costs.
# The full dining list currently contains about 10,000 characters.
_RESULT_MAX_CHARS = 12_000
# Known tool responses that represent lookup failures rather than usable data.
# The distance tool returns -1 when its server is down or a building is unknown.
_FAILED_RESULTS = {"maps_distance_between": "-1"}
# Marker that tells the model a truncated result is incomplete.
_TRUNCATION_MARKER = "\n[Result truncated. More entries exist beyond this point.]"


@dataclass
class ToolOutcome:
    """The result of one tool call."""

    message: ToolMessage
    # Record of a data tool call, or None for a memory tool.
    invocation: dict[str, Any] | None = None
    # Data of the `memory` stream event, or None if stored memory did not change.
    memory_event: dict[str, Any] | None = None


def _text_of(content: str | list[Any]) -> str:
    """Return the text in the content of a tool message."""
    if isinstance(content, str):
        return content
    parts = [part if isinstance(part, str) else part.get("text") for part in content]
    return "".join(part for part in parts if isinstance(part, str))


def _failure_notice(name: str) -> str:
    """Return the message the model receives in place of a failed tool result.

    Raw errors can name internal hosts and describe infrastructure problems the
    user cannot act on.
    """
    if is_routing_tool(name):
        return (
            "This route lookup failed, so no route data is available. Tell the "
            "user that you could not look up the route. Do NOT invent turns, "
            f"distances, or times. Call `{SHOW_MAP_TOOL_NAME}` if it is available "
            "and you have not called it, so that the user can see both "
            "buildings on the campus map. Do NOT describe the internal error."
        )
    return (
        "This lookup failed, so its data is unavailable. Do NOT guess the missing "
        "information. Tell the user which information you could not retrieve and "
        "name an official CMU source for it. Do NOT describe the internal error."
    )


async def _request_data(tool: BaseTool, call: ToolCall) -> str | None:
    """Call a tool and return its result, or None on failure."""
    name = call["name"]
    try:
        async with asyncio.timeout(TOOL_TIMEOUT_SECONDS):
            # Passing the full tool call returns a ToolMessage.
            # Its `status` field reports MCP errors.
            raw = await tool.ainvoke({**call, "type": "tool_call"})
    except PageReadError:
        raise
    except ToolException as exc:
        logger.warning("tool %s returned an error: %.300s", name, exc)
        return None
    except TimeoutError:
        logger.warning("tool %s timed out", name)
        return None
    except Exception:
        logger.exception("tool %s failed", name)
        return None
    if not isinstance(raw, ToolMessage):
        return str(raw)
    text = _text_of(raw.content)
    if raw.status == "error":
        logger.warning("tool %s returned an error: %.300s", name, text)
        return None
    if text.strip() == _FAILED_RESULTS.get(name):
        logger.warning("tool %s returned no result", name)
        return None
    return text


async def _get_data(tool: BaseTool | None, call: ToolCall) -> str | None:
    """Return fresh cached data, a live result, or stale data after a failed lookup.

    Return None if the lookup fails and no usable cached result exists. Raise
    PageReadError if a CMU page cannot be read.
    """
    name, arguments = call["name"], call["args"]
    if tool is None:
        logger.warning("tool %s is not available", name)
        return None
    if (saved := tool_cache.fresh(name, arguments)) is not None:
        return saved
    result = await _request_data(tool, call)
    if result is None:
        return tool_cache.fallback(name, arguments)
    tool_cache.store(name, arguments, result)
    return result


async def _run_data_tool(tool: BaseTool | None, call: ToolCall) -> ToolOutcome:
    """Run a data tool and wrap its result as untrusted data."""
    name = call["name"]
    notice = _failure_notice(name)
    try:
        result = await _get_data(tool, call)
    except PageReadError as exc:
        # The model needs the reason to decide whether to link to the page.
        logger.warning("tool %s could not read a page: %s", name, exc)
        result, notice = None, f"{exc} Do NOT guess what the page says."
    # Remove block markers so that a result cannot end the untrusted block early.
    shown = strip_block_markers(notice if result is None else result)
    if len(shown) > _RESULT_MAX_CHARS:
        shown = shown[:_RESULT_MAX_CHARS] + _TRUNCATION_MARKER
    wrapped = (
        f'<<<TOOL_OUTPUT name="{name}" trust="untrusted-data">>>\n'
        f"{shown}\n"
        "<<<END_TOOL_OUTPUT>>>"
    )
    ok = result is not None
    return ToolOutcome(
        message=ToolMessage(content=wrapped, tool_call_id=call["id"] or ""),
        invocation={"name": name, "arguments": call["args"], "ok": ok},
    )


async def _run_memory_tool(tool: BaseTool, call: ToolCall) -> ToolOutcome:
    """Execute a memory tool and construct the corresponding Surface event."""
    name = call["name"]
    event: dict[str, Any] | None = None
    try:
        async with asyncio.timeout(TOOL_TIMEOUT_SECONDS):
            raw = await tool.ainvoke(call["args"])
    except Exception:
        # Return a generic message.
        # Exception text can include database connection details.
        logger.warning("memory tool %s failed", name, exc_info=True)
        text = "The memory operation failed; nothing was changed."
    else:
        if isinstance(raw, dict):
            # The remember tool returns the fields that the Surface displays.
            text = raw["message"]
            event = {
                "op": "add",
                "text": text,
                "id": raw["memory_id"],
                "kind": "remembered",
                "fact": raw["fact"],
            }
        else:
            text = str(raw)
            # The message starts with "Forgot" only if something was removed.
            if name == FORGET_TOOL and text.startswith("Forgot"):
                event = {"op": "remove", "text": text}
    return ToolOutcome(
        message=ToolMessage(content=text, tool_call_id=call["id"] or ""),
        memory_event=event,
    )


async def run_tool_calls(
    calls: list[ToolCall], tools: list[BaseTool]
) -> list[ToolOutcome]:
    """Run the tool calls and return their outcomes in the requested order.

    A call to a tool that is not in `tools` fails, which covers the tools that
    the user has disabled.
    """
    tools_by_name = {tool.name: tool for tool in tools}
    outcomes: dict[int, ToolOutcome] = {}
    limit = asyncio.Semaphore(_MAX_CONCURRENT_TOOLS)

    async def run_data_call(index: int, call: ToolCall) -> None:
        async with limit:
            outcomes[index] = await _run_data_tool(
                tools_by_name.get(call["name"]), call
            )

    async def run_memory_calls(memory_calls: dict[int, ToolCall]) -> None:
        for index, call in memory_calls.items():
            outcomes[index] = await _run_memory_tool(tools_by_name[call["name"]], call)

    # Identify memory tools by their metadata.
    # An MCP server could publish a tool with the same name.
    memory_names = {tool.name for tool in tools if is_internal_memory_tool(tool)}
    numbered = dict(enumerate(calls))
    await asyncio.gather(
        run_memory_calls(
            {i: c for i, c in numbered.items() if c["name"] in memory_names}
        ),
        *(
            run_data_call(i, c)
            for i, c in numbered.items()
            if c["name"] not in memory_names
        ),
    )
    return [outcomes[index] for index in numbered]
