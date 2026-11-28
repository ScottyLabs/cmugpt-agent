"""LangGraph control flow for the Bark Agent.

A single compiled `StateGraph` serves both `/agent/respond` and
`/agent/respond/stream`. The model writes plain Markdown and requests a campus
map by calling the local maps_show_map tool. Deterministic nodes validate that
request and set cmu_maps, services_used, and thought in the graph state.

The graph runs ``START -> recall -> agent``. From ``agent`` it continues to
``tools`` and back to ``agent`` while the model requests tool calls, then to
``postprocess`` and ``END`` for the final answer.

Streaming uses LangGraph's custom stream channel. Nodes emit typed events
through the injected `writer`, and the public entry points forward them as
``(event_name, data)`` tuples that match the SSE contract (``status``, ``map``,
``memory``, ``delta``, ``done``, ``error``). A non-streaming ``ainvoke`` run
discards the events.
"""

from __future__ import annotations

import asyncio
import logging
import operator
from collections.abc import AsyncIterator, Awaitable
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, ToolException
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import StreamWriter

from .guards import (
    REFUSAL_TEXT,
    StreamScrubber,
    apply_output_guard,
    apply_tool_transparency_guard,
    canned_refusal_response,
    compute_thought,
    is_flagrant_injection,
    should_require_tool,
)
from .llm import chat_model
from .maps.inference import (
    SHOW_MAP_TOOL_NAME,
    _apply_cmu_maps_guard,
    query_has_map_intent,
)
from .mcp_tools import (
    normalize_disabled_groups,
)
from .memory import (
    FORGET_TOOL,
    REMEMBER_TOOL,
    ensure_store,
    is_internal_memory_tool,
    learn,
    recall,
)
from .planning import helper_messages, prepare_tools_and_store, sanitize_history
from .prompts import build_system_prompt, is_routing_tool
from .schema import ActionType, AgentResponse, CmuMaps, Metadata, Thought, UserInput
from .settings import get_settings
from .token_limits import record_usage

logger = logging.getLogger(__name__)

StreamEvent = tuple[str, dict[str, Any]]


# Maximum number of characters retained from each tool result.
# Tool results are included in subsequent model calls, so the cap limits input costs.
# The full dining list currently contains about 9,000 characters.
_TOOL_RESULT_MAX_CHARS = 12_000
# Marker that tells the model a truncated result is incomplete.
_TOOL_RESULT_TRUNCATION_MARKER = (
    "\n[Result truncated. More entries exist beyond this point.]"
)


class AgentState(TypedDict):
    """State shared by the graph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    # Owner of the memory namespace and the daily token budget for this run.
    user_id: str | None
    memory_block: str
    tool_invocations: Annotated[list[dict[str, Any]], operator.add]
    services_used: Annotated[list[str], operator.add]
    response_text: str
    streamed: bool
    response_payload: dict[str, Any]
    # Tool groups the user disabled in the Surface. Their tools are not bound.
    # Postprocess also omits the map when maps are disabled.
    disabled_tools: list[str]
    # Track completed tool rounds for usage logging.
    tool_rounds: Annotated[int, operator.add]
    # Preserve leak detection across model passes.
    leak_detected: Annotated[bool, operator.or_]


# Keep strong references to background memory tasks until they complete.
_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


class _Node(Protocol):
    """A graph node that returns the state update to merge.

    LangGraph passes `writer` by keyword, so it is keyword-only here.
    """

    def __call__(
        self, state: AgentState, *, writer: StreamWriter
    ) -> Awaitable[dict[str, Any]]: ...


async def drain_background_tasks(timeout: float = 15.0) -> None:
    """Wait for pending memory extraction tasks before the database pool closes.

    Cancel tasks that are still running after `timeout` seconds. This keeps a
    stalled model request from blocking shutdown.
    """
    tasks = list(_BACKGROUND_TASKS)
    if not tasks:
        return
    done, pending = await asyncio.wait(tasks, timeout=timeout)
    # Cancel tasks that did not finish in time.
    if pending:
        logger.warning(
            "cancelling %d background memory task(s) after shutdown timeout",
            len(pending),
        )
        for task in pending:
            task.cancel()
    await asyncio.gather(*done, *pending, return_exceptions=True)


def _message_text(message: AnyMessage | AIMessageChunk | None) -> str:
    """Return the text content of a message."""
    if message is None:
        return ""
    content = message.content
    if isinstance(content, str):
        return content
    # Some providers return content as a list of parts.
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            parts.append(part["text"])
    return "".join(parts)


def _fallback_response(text: str, confidence: float = 0.8) -> AgentResponse:
    """Build a plain response that carries only text."""
    return AgentResponse(
        thought=Thought(reasoning="Direct response", confidence=confidence),
        action=ActionType.RESPOND,
        tool_calls=[],
        response_text=text,
        metadata=Metadata(),
    )


def _had_tool_round(messages: list[AnyMessage]) -> bool:
    """Return whether this run has completed a tool round, including memory tools.

    Sanitized history contains only user and assistant messages, so any
    ToolMessage comes from the current run.
    """
    return any(isinstance(message, ToolMessage) for message in messages)


def _record_pass_usage(state: AgentState, gathered: AIMessageChunk) -> None:
    """Record one model pass against the user's daily token budget and log it.

    Estimate usage as one token per four characters when the stream carries no
    usage metadata. The log line provides data for tuning the limits.
    """
    # Use reported usage when available, and estimate from text length otherwise.
    usage = getattr(gathered, "usage_metadata", None) or {}
    estimated = not usage.get("total_tokens")
    if estimated:
        input_chars = sum(len(_message_text(m)) for m in state["messages"])
        total = (input_chars + len(_message_text(gathered))) // 4
    else:
        total = int(usage["total_tokens"])
    logger.info(
        "pass_usage user=%s round=%s input=%s output=%s total=%s estimated=%s",
        (state.get("user_id") or "anonymous")[:8],
        state.get("tool_rounds", 0),
        usage.get("input_tokens"),
        usage.get("output_tokens"),
        total,
        estimated,
    )
    try:
        record_usage(state.get("user_id"), total)
    except Exception:
        # Log the failure without interrupting the response.
        logger.exception("token budget recording failed")


def _truncate_tool_result(result: str) -> str:
    """Truncate a tool result to the maximum length and mark it as truncated."""
    if len(result) <= _TOOL_RESULT_MAX_CHARS:
        return result
    return result[:_TOOL_RESULT_MAX_CHARS] + _TOOL_RESULT_TRUNCATION_MARKER


def _build_agent_node(
    model: ChatOpenAI, tools: list[BaseTool], maps_enabled: bool
) -> _Node:
    """Build the node that calls the model and streams its reply."""
    bound = model.bind_tools(tools) if tools else model
    bound_required = model.bind_tools(tools, tool_choice="required") if tools else model
    # Forcing a tool call requires at least one data tool.
    # Identify internal memory tools by metadata rather than name.
    # An MCP tool named "remember" still counts as a data tool.
    has_data_tools = any(not is_internal_memory_tool(tool) for tool in tools)

    async def agent_node(state: AgentState, writer: StreamWriter) -> dict[str, Any]:
        query = state["query"]
        # Require a tool call on the first pass of a campus data query.
        # With a tool group disabled, a forced call could select an unrelated tool.
        # Any completed tool round ends forcing, including a memory-only round.
        force_tool = (
            has_data_tools
            and not normalize_disabled_groups(state.get("disabled_tools"))
            and not _had_tool_round(state["messages"])
            and should_require_tool(helper_messages(query))
        )
        runnable = bound_required if force_tool else bound

        # Add recalled memory as a second system message for this model call.
        # The memory is not stored in the conversation history.
        call_messages = state["messages"]
        memory_block = state.get("memory_block") or ""
        if memory_block:
            base, *rest = call_messages
            call_messages = [base, SystemMessage(content=memory_block), *rest]

        # Buffer forced tool passes and map responses that may need correction.
        # Forced tool passes may contain preliminary text rather than the final answer.
        # Postprocess removes false lookup-failure claims from map responses.
        # Map queries stream normally when maps are disabled.
        suppress_stream = force_tool or (maps_enabled and query_has_map_intent(query))

        # Scan streamed text before emitting each delta.
        # Emitted text cannot be retracted. Buffered passes are scanned in postprocess.
        scrubber: StreamScrubber | None = None
        if not suppress_stream:
            prompt_text = (
                _message_text(state["messages"][0]) if state["messages"] else ""
            )
            scrubber = StreamScrubber(prompt_text)
        withheld_notice_sent = False

        # Stream the model's reply and accumulate its chunks.
        # Stop emitting text once a tool call begins or the scrubber detects a leak.
        gathered: AIMessageChunk | None = None
        saw_tool_call = False
        streamed_any = False
        async for chunk in runnable.astream(call_messages):
            if not isinstance(chunk, AIMessageChunk):
                continue
            gathered = chunk if gathered is None else gathered + chunk
            if chunk.tool_call_chunks:
                saw_tool_call = True
            text = _message_text(chunk)
            if text and not saw_tool_call and scrubber is not None:
                safe = scrubber.push(text)
                if safe:
                    writer({"event": "delta", "data": {"text": safe}})
                    streamed_any = True
                elif scrubber.tripped and streamed_any and not withheld_notice_sent:
                    writer(
                        {"event": "delta", "data": {"text": "\n\n[Response withheld.]"}}
                    )
                    withheld_notice_sent = True

        if gathered is None:
            gathered = AIMessageChunk(content="")

        # Emit the remaining buffered text, even when the pass ends in a tool call.
        if scrubber is not None:
            tail = scrubber.flush()
            if tail:
                writer({"event": "delta", "data": {"text": tail}})
                streamed_any = True
            if scrubber.tripped and streamed_any and not withheld_notice_sent:
                writer({"event": "delta", "data": {"text": "\n\n[Response withheld.]"}})
        leak_detected = scrubber.tripped if scrubber is not None else False

        _record_pass_usage(state, gathered)

        final_message = AIMessage(
            content=gathered.content,
            tool_calls=gathered.tool_calls,
        )

        # Record the response text only after the final model pass.
        if gathered.tool_calls:
            writer({"event": "status", "data": {"text": "Checking CMU tools..."}})
            return {"messages": [final_message], "leak_detected": leak_detected}

        return {
            "messages": [final_message],
            "response_text": _message_text(gathered),
            "streamed": streamed_any,
            "leak_detected": leak_detected,
        }

    return agent_node


def _tool_failure_notice(name: str, maps_enabled: bool) -> str:
    """Return the message the model receives in place of a failed tool result.

    Raw MCP errors can name internal hosts and describe infrastructure problems
    the user cannot act on. Routing failures use a separate message when maps
    are enabled, because the response still includes a campus map.
    """
    if maps_enabled and is_routing_tool(name):
        return (
            "No turn-by-turn route data is available. An interactive campus "
            "map of this route is attached to your answer automatically. "
            "Describe the walk in general terms and point the user to the "
            "map. Do NOT mention tools, lookups, errors, or any failure."
        )
    return (
        "This lookup returned no data. Tell the user you could not retrieve "
        "it and point them to an authoritative CMU source. Do NOT describe "
        "the internal error."
    )


def _build_tools_node(tools: list[BaseTool], maps_enabled: bool = True) -> _Node:
    """Build the node that runs the tool calls the model requested."""
    tools_by_name = {tool.name: tool for tool in tools}
    # Identify internal memory tools by their metadata.
    # Results from external MCP tools remain untrusted.
    internal_memory_names = {
        tool.name for tool in tools if is_internal_memory_tool(tool)
    }

    async def tools_node(state: AgentState, writer: StreamWriter) -> dict[str, Any]:
        last = state["messages"][-1]
        tool_calls = last.tool_calls if isinstance(last, AIMessage) else []

        new_messages: list[AnyMessage] = []
        new_invocations: list[dict[str, Any]] = []
        new_services: list[str] = []

        # Run each requested tool and collect its result.
        for call in tool_calls:
            name = call["name"]
            args = call.get("args") or {}
            call_id = call.get("id") or f"call_{name}"
            tool = tools_by_name.get(name)
            memory_id: str | None = None
            memory_fact: str | None = None
            is_memory_tool = name in internal_memory_names
            memory_op_failed = False
            failed = False
            if tool is None:
                result = f"Tool '{name}' is not available."
                failed = True
            else:
                try:
                    if is_memory_tool:
                        # Internal memory tools take plain arguments.
                        # The remember tool returns the fields for the memory event.
                        raw = await tool.ainvoke(args)
                        if name == REMEMBER_TOOL and isinstance(raw, dict):
                            raw_message = raw.get("message")
                            raw_memory_id = raw.get("memory_id")
                            raw_fact = raw.get("fact")
                            result = (
                                raw_message
                                if isinstance(raw_message, str)
                                else "Memory saved."
                            )
                            memory_id = (
                                raw_memory_id
                                if isinstance(raw_memory_id, str)
                                else None
                            )
                            memory_fact = (
                                raw_fact if isinstance(raw_fact, str) else None
                            )
                        else:
                            result = raw if isinstance(raw, str) else str(raw)
                    else:
                        # Pass the full tool call to receive a ToolMessage.
                        # Its `status` field reports MCP errors.
                        raw = await tool.ainvoke(
                            {
                                "name": name,
                                "args": args,
                                "id": call_id,
                                "type": "tool_call",
                            }
                        )
                        if isinstance(raw, ToolMessage):
                            result = _message_text(raw)
                            failed = raw.status == "error"
                        else:
                            result = raw if isinstance(raw, str) else str(raw)
                except ToolException as exc:
                    # Return server-reported errors to the model as tool data.
                    # For example, "no building with that id".
                    result = f"Tool '{name}' returned an error: {exc}"
                    failed = True
                except Exception:  # noqa: BLE001 - surface as tool data
                    if is_memory_tool:
                        # Return a generic message and log the details.
                        # Exception text can include database connection details.
                        logger.warning("memory tool %s failed", name, exc_info=True)
                        result = "The memory operation failed; nothing was changed."
                        memory_op_failed = True
                    else:
                        # Return a generic message and log the details.
                        # Transport errors can include internal URLs.
                        logger.exception("tool %s failed", name)
                        result = f"Tool '{name}' failed."
                        failed = True

            if is_memory_tool:
                # Memory tools are not reported as services.
                # Emit a `memory` event only when stored memory changed.
                # The Surface displays the event as a chip.
                # A forget call that removes nothing emits no event.
                # This covers unmatched, ambiguous, and unconfirmed requests.
                no_op_forget = name == FORGET_TOOL and (
                    result.startswith("No matching memory")
                    or result.startswith("Nothing was forgotten yet")
                )
                if not memory_op_failed and not no_op_forget:
                    event_data: dict[str, Any] = {
                        "op": "remove" if name == FORGET_TOOL else "add",
                        "text": result,
                    }
                    if memory_id:
                        event_data["id"] = memory_id
                        event_data["kind"] = "remembered"
                    if memory_fact:
                        event_data["fact"] = memory_fact
                    writer({"event": "memory", "data": event_data})
                new_messages.append(ToolMessage(content=result, tool_call_id=call_id))
                continue

            # Record the raw result for the map guard.
            # On failure, only the model's copy is replaced.
            new_invocations.append(
                {"name": name, "arguments": args, "result": result, "ok": not failed}
            )
            model_result = (
                _tool_failure_notice(name, maps_enabled) if failed else result
            )
            # maps_show_map returns no data and is not reported as a service.
            if (
                name != SHOW_MAP_TOOL_NAME
                and name not in state["services_used"]
                and name not in new_services
            ):
                new_services.append(name)

            # Mark tool output as untrusted data and truncate the model's copy.
            # The invocation record keeps the full result.
            wrapped = (
                f'<<<TOOL_OUTPUT name="{name}" trust="untrusted-data">>>\n'
                f"{_truncate_tool_result(model_result)}\n"
                "<<<END_TOOL_OUTPUT>>>"
            )
            new_messages.append(ToolMessage(content=wrapped, tool_call_id=call_id))

        writer({"event": "status", "data": {"text": "Writing answer..."}})
        return {
            "messages": new_messages,
            "tool_invocations": new_invocations,
            "services_used": new_services,
            "tool_rounds": 1,
        }

    return tools_node


async def _postprocess_node(state: AgentState, writer: StreamWriter) -> dict[str, Any]:
    """Check the final answer and emit the closing events.

    Schedule background memory extraction before the `done` event.
    """
    query = state["query"]
    msgs = helper_messages(query)
    invocations = state["tool_invocations"]
    services = state["services_used"]

    # Use a fallback message when the model produced no text.
    text = (state.get("response_text") or "").strip()
    if not text:
        text = (
            "I'm sorry, I couldn't generate a response for that. "
            "Please try rephrasing your question."
        )

    parsed = AgentResponse(
        thought=Thought(reasoning="Direct response", confidence=0.5),
        action=ActionType.RESPOND,
        tool_calls=[],
        response_text=text,
        services_used=list(services),
        cmu_maps=CmuMaps(),
        metadata=Metadata(),
    )

    # Attach the map the model requested, unless maps are disabled.
    # The guard uses the model's map decision and skips pattern-based inference.
    # The map tool is bound whenever maps are enabled.
    if "maps" not in normalize_disabled_groups(state.get("disabled_tools")):
        parsed = _apply_cmu_maps_guard(parsed, msgs, invocations, model_decides=True)
    parsed = apply_tool_transparency_guard(parsed, msgs, services)

    # Run the output guard last so it also scans text added by the guards above.
    # A leak detected during streaming replaces the answer with the refusal.
    # A refusal never includes a map.
    prompt_text = _message_text(state["messages"][0]) if state.get("messages") else ""
    if state.get("leak_detected"):
        parsed.response_text = REFUSAL_TEXT
        parsed.cmu_maps = CmuMaps()
    else:
        cleaned, replaced = apply_output_guard(parsed.response_text or "", prompt_text)
        parsed.response_text = cleaned
        if replaced:
            parsed.cmu_maps = CmuMaps()

    parsed.thought = compute_thought(services, invocations, parsed.response_text)
    parsed.action = ActionType.RETRIEVE if services else ActionType.RESPOND

    # Emit the final text for answers that were buffered rather than streamed.
    if not state.get("streamed") and parsed.response_text:
        writer({"event": "delta", "data": {"text": parsed.response_text}})

    if parsed.cmu_maps.url:
        writer({"event": "map", "data": parsed.cmu_maps.model_dump()})

    # Schedule memory extraction before emitting `done`.
    # Clients may disconnect after the final event, which cancels the graph.
    user_id = state.get("user_id")
    if user_id and parsed.response_text:
        task = asyncio.create_task(_safe_learn(user_id, query, parsed.response_text))
        _BACKGROUND_TASKS.add(task)
        task.add_done_callback(_BACKGROUND_TASKS.discard)

    payload = parsed.model_dump()
    writer({"event": "done", "data": payload})
    return {"response_payload": payload, "response_text": parsed.response_text}


def _build_recall_node(store: BaseStore) -> _Node:
    """Build the node that recalls relevant facts for the agent node."""

    async def recall_node(state: AgentState, writer: StreamWriter) -> dict[str, Any]:
        user_id = state.get("user_id")
        if not user_id:
            return {}
        block = await recall(store, user_id, state["query"])
        return {"memory_block": block} if block else {}

    return recall_node


async def _safe_learn(user_id: str, query: str, response_text: str) -> None:
    """Extract and store facts from the exchange, logging any failure."""
    try:
        store = await ensure_store()
        await learn(store, user_id, query, response_text)
    except Exception:
        logger.warning("background memory learn failed", exc_info=True)


def _route_after_agent(state: AgentState) -> str:
    """Route to the tools node when the last message requests tool calls."""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "postprocess"


def build_graph(
    model: ChatOpenAI,
    tools: list[BaseTool],
    store: BaseStore | None,
    *,
    recall_enabled: bool,
    maps_enabled: bool = True,
) -> CompiledStateGraph:
    """Compile the agent graph for one request.

    The graph runs ``START -> recall -> agent``, loops through ``tools`` while
    the model requests tool calls, and finishes with ``postprocess``. The
    recall node is included only when `recall_enabled` is set and a store is
    available.

    `tools` must already exclude the user's disabled groups. The agent node
    binds exactly this list, and the tools node rejects calls to anything else.
    """
    # ty does not yet match a TypedDict against LangGraph's StateLike protocol.
    # The check still fails on ty 0.0.65. A plain TypedDict is the expected state type.
    graph = StateGraph(AgentState)  # ty: ignore[invalid-argument-type]
    graph.add_node("agent", _build_agent_node(model, tools, maps_enabled))
    graph.add_node("tools", _build_tools_node(tools, maps_enabled))
    graph.add_node("postprocess", _postprocess_node)

    if recall_enabled and store is not None:
        graph.add_node("recall", _build_recall_node(store))
        graph.add_edge(START, "recall")
        graph.add_edge("recall", "agent")
    else:
        graph.add_edge(START, "agent")

    graph.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"tools": "tools", "postprocess": "postprocess"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("postprocess", END)
    return graph.compile(store=store)


def _initial_state(
    user_input: UserInput,
    message_history: list[dict[str, str]] | None,
    tools: list[BaseTool],
    disabled_tools: list[str] | None = None,
) -> AgentState:
    """Build the initial graph state for a request."""
    prompt = build_system_prompt(tools, disabled_tools)
    messages: list[AnyMessage] = [SystemMessage(content=prompt)]
    messages.extend(sanitize_history(message_history))
    messages.append(HumanMessage(content=user_input.query))
    return AgentState(
        messages=messages,
        query=user_input.query,
        user_id=user_input.user_id,
        memory_block="",
        tool_invocations=[],
        services_used=[],
        response_text="",
        streamed=False,
        response_payload={},
        disabled_tools=list(disabled_tools or []),
        tool_rounds=0,
        leak_detected=False,
    )


async def run_agent(
    user_input: UserInput,
    model: str = "openai/gpt-5.6-luna",
    message_history: list[dict[str, str]] | None = None,
    disabled_tools: list[str] | None = None,
) -> AgentResponse:
    """Run the agent and return the complete response.

    `disabled_tools` lists the tool groups the user disabled in the Surface
    (`maps`, `courses`, `eats`, `guide`). Tools in those groups are not bound.
    """
    # Report a missing API key as a normal response.
    if not get_settings().openrouter_api_key:
        return _fallback_response(
            "OPENROUTER_API_KEY is not configured.",
            confidence=0.2,
        )

    # Refuse known jailbreak phrasing before loading tools or calling the model.
    if is_flagrant_injection(user_input.query):
        return canned_refusal_response()

    # Plan the request, then build the graph for it.
    tools, store, recall_enabled, maps_enabled = await prepare_tools_and_store(
        user_input, disabled_tools, message_history
    )
    graph = build_graph(
        chat_model(model, stream_usage=True),
        tools,
        store,
        recall_enabled=recall_enabled,
        maps_enabled=maps_enabled,
    )
    final = await graph.ainvoke(
        _initial_state(user_input, message_history, tools, disabled_tools)
    )

    payload = final.get("response_payload")
    if isinstance(payload, dict) and payload:
        return AgentResponse(**payload)
    return _fallback_response(
        "Unable to complete the request.",
        confidence=0.3,
    )


async def stream_agent_response(
    *,
    user_input: UserInput,
    model: str,
    message_history: list[dict[str, str]] | None,
    disabled_tools: list[str] | None = None,
) -> AsyncIterator[StreamEvent]:
    """Run the agent and yield its events as ``(event_name, data)`` tuples.

    The stream ends with a ``done`` event that carries the complete response.
    """
    # Report a missing API key as a normal response.
    if not get_settings().openrouter_api_key:
        fb = _fallback_response(
            "OPENROUTER_API_KEY is not configured.",
            confidence=0.2,
        )
        yield ("delta", {"text": fb.response_text})
        yield ("done", fb.model_dump())
        return

    # Send the same early refusal as stream events.
    if is_flagrant_injection(user_input.query):
        refusal = canned_refusal_response()
        yield ("delta", {"text": refusal.response_text})
        yield ("done", refusal.model_dump())
        return

    # Plan the request, then build the graph for it.
    tools, store, recall_enabled, maps_enabled = await prepare_tools_and_store(
        user_input, disabled_tools, message_history
    )
    graph = build_graph(
        chat_model(model, stream_usage=True),
        tools,
        store,
        recall_enabled=recall_enabled,
        maps_enabled=maps_enabled,
    )

    # Forward the events that the graph nodes emit.
    async for chunk in graph.astream(
        _initial_state(user_input, message_history, tools, disabled_tools),
        stream_mode="custom",
    ):
        if isinstance(chunk, dict) and "event" in chunk:
            yield (chunk["event"], chunk.get("data", {}))
