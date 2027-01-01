"""LangGraph control flow for the Bark Agent.

The same `StateGraph` serves complete and streamed answers. The model
writes plain Markdown and requests a campus map by calling the local
maps_show_map tool. Deterministic nodes validate that request and set cmu_maps,
services_used, and thought in the graph state.

The graph runs ``START -> context -> agent``. From ``agent`` it continues to
``tools`` and back to ``agent`` while the model requests tool calls, then to
``postprocess`` and ``END`` for the final answer.

Streaming uses LangGraph's custom stream channel. Nodes emit typed events
through the injected `writer`, and `stream_agent_response` forwards them as
``(event_name, data)`` tuples that match the SSE contract (``status``, ``map``,
``memory``, ``delta``, ``done``).

The final response normally repeats the streamed text, so the stored answer
matches what the user saw. The exceptions are answers that leak the system prompt
or a secret, which are replaced or redacted here, and answers that fail
moderation, which turn.py replaces.
"""

from __future__ import annotations

import asyncio
import logging
import operator
from collections.abc import AsyncIterator, Awaitable
from typing import Annotated, Any, Protocol, TypedDict

import httpx
import openai
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StreamWriter

from .answer_check import check_answer, is_sampled
from .background import spawn
from .guards import (
    REFUSAL_TEXT,
    StreamScrubber,
    apply_output_guard,
    canned_refusal_response,
    compute_thought,
    is_flagrant_injection,
)
from .knowledge import SEARCH_PAGES_TOOL_NAME
from .llm import chat_model, reported_cost, reported_tokens
from .maps.inference import SHOW_MAP_TOOL_NAME, requested_map
from .planning import TurnPlan, build_turn_context, plan_turn, sanitize_history
from .prompts import PROTECTED_RULES, build_system_prompt
from .schema import ActionType, AgentResponse, CmuMaps, Thought, UserInput
from .settings import get_settings
from .tool_execution import run_tool_calls
from .usage_limits import record_cost

logger = logging.getLogger(__name__)

StreamEvent = tuple[str, dict[str, Any]]

# Maximum number of tool rounds in one turn.
# The model must answer with the data it has after the last round.
MAX_TOOL_ROUNDS = 6
# Each round takes two graph steps. The remaining steps are context,
# postprocess, and the final model pass.
_RECURSION_LIMIT = 2 * MAX_TOOL_ROUNDS + 5

_NO_ANSWER_TEXT = (
    "I'm sorry, I couldn't generate a response for that. "
    "Please try rephrasing your question."
)
_WITHHELD_NOTICE = "\n\n[Response withheld.]"


class AgentState(TypedDict):
    """State shared by the graph nodes."""

    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    model: str
    # User ID for memory and usage accounting.
    user_id: str | None
    # Request-specific context (date, memory, and CMU pages) and its message position.
    turn_context: str
    context_index: int
    # The part of the context used to verify sampled answers, and its links.
    context_data: str
    page_urls: list[str]
    # Data tool calls, including the tools that display a map.
    tool_invocations: Annotated[list[dict[str, Any]], operator.add]
    tool_rounds: Annotated[int, operator.add]
    # Text emitted during model passes that ended in tool calls.
    preamble: Annotated[str, operator.add]
    response_text: str
    leak_detected: Annotated[bool, operator.or_]
    response_payload: dict[str, Any]


class _Node(Protocol):
    """A graph node that returns the state update to merge.

    LangGraph passes `writer` by keyword, so it is keyword-only here.
    """

    def __call__(
        self, state: AgentState, *, writer: StreamWriter
    ) -> Awaitable[dict[str, Any]]: ...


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


# Most recent cost per token, used to estimate the cost of cancelled passes.
# It starts at the rate of a typical request to the default model.
_cost_per_token = {"latest": 3e-8}


def _record_pass_usage(
    state: AgentState, messages: list[AnyMessage], gathered: AIMessageChunk | None
) -> None:
    """Log the usage of one model pass and record its cost for the user.

    The provider reports no usage for a cancelled pass. In that case, estimate
    the cost at one token per four characters. The database write runs in the
    background so it does not delay the answer.
    """
    total = reported_tokens(gathered) if gathered is not None else 0
    cost = reported_cost(gathered) if gathered is not None else 0.0
    if total and cost:
        _cost_per_token["latest"] = cost / total
    else:
        characters = sum(len(_message_text(message)) for message in messages)
        total = total or (characters + len(_message_text(gathered))) // 4
        cost = total * _cost_per_token["latest"]
    usage = getattr(gathered, "usage_metadata", None) or {}
    logger.info(
        "pass_usage user=%s round=%s input=%s cached=%s output=%s total=%s cost=%.6f",
        (state["user_id"] or "anonymous")[:8],
        state["tool_rounds"],
        usage.get("input_tokens"),
        (usage.get("input_token_details") or {}).get("cache_read"),
        usage.get("output_tokens"),
        total,
        cost,
    )
    spawn("usage", record_cost(state["user_id"], cost))


def _is_transient(exc: Exception) -> bool:
    """Check whether the failure is retryable."""
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code >= 500
    return isinstance(exc, openai.APIError | httpx.TransportError | TimeoutError)


class _AnswerStream:
    """Check the text of one model pass and send the safe part to the user."""

    def __init__(self, writer: StreamWriter) -> None:
        self._writer = writer
        self._scrubber = StreamScrubber(PROTECTED_RULES)
        self.sent = ""

    def _send(self, text: str) -> None:
        if text:
            self._writer({"event": "delta", "data": {"text": text}})
            self.sent += text

    def push(self, text: str) -> None:
        """Add model text and send the part that has been checked."""
        self._send(self._scrubber.push(text))

    def finish(self) -> bool:
        """Send the remaining text and return whether a leak was detected."""
        self._send(self._scrubber.flush())
        if self._scrubber.tripped and self.sent:
            self._send(_WITHHELD_NOTICE)
        return self._scrubber.tripped


def _build_agent_node(model: ChatOpenAI, tools: list[BaseTool]) -> _Node:
    """Build the node that calls the model and streams its reply."""
    bound = model.bind_tools(tools) if tools else model
    # Keep the tools bound on the final pass so the prompt prefix stays cacheable.
    bound_final = model.bind_tools(tools, tool_choice="none") if tools else model

    async def agent_node(state: AgentState, writer: StreamWriter) -> dict[str, Any]:
        can_call_tools = state["tool_rounds"] < MAX_TOOL_ROUNDS
        runnable = bound if can_call_tools else bound_final

        # Place the context directly before the user's message.
        # Earlier messages then stay the same between turns and remain cacheable.
        index = state["context_index"]
        messages = [
            *state["messages"][:index],
            SystemMessage(content=state["turn_context"]),
            *state["messages"][index:],
        ]

        # Stream the reply. Retry once if the request fails before any text is sent.
        retried = False
        while True:
            answer = _AnswerStream(writer)
            gathered: AIMessageChunk | None = None
            try:
                async for chunk in runnable.astream(messages):
                    if not isinstance(chunk, AIMessageChunk):
                        continue
                    gathered = chunk if gathered is None else gathered + chunk
                    # Ignore any text that follows the start of a tool call.
                    if not gathered.tool_call_chunks:
                        answer.push(_message_text(chunk))
                break
            except Exception as exc:
                if retried or answer.sent or not _is_transient(exc):
                    _record_pass_usage(state, messages, gathered)
                    raise
                logger.warning("model request failed, retrying", exc_info=True)
                retried = True
            except asyncio.CancelledError:
                # Account for tokens used before cancellation.
                _record_pass_usage(state, messages, gathered)
                raise

        leak_detected = answer.finish()
        _record_pass_usage(state, messages, gathered)

        tool_calls = gathered.tool_calls if gathered and can_call_tools else []
        update: dict[str, Any] = {
            "messages": [
                AIMessage(content=_message_text(gathered), tool_calls=tool_calls)
            ],
            "leak_detected": leak_detected,
        }
        if tool_calls:
            # Separate any text sent so far from the answer that follows the tools.
            if answer.sent:
                writer({"event": "delta", "data": {"text": "\n\n"}})
                update["preamble"] = answer.sent + "\n\n"
            writer({"event": "status", "data": {"text": "Checking CMU tools..."}})
        else:
            update["response_text"] = answer.sent
        return update

    return agent_node


def _build_tools_node(tools: list[BaseTool], cleared: asyncio.Event | None) -> _Node:
    """Build the node that runs the tool calls the model requested.

    `cleared` is set once the user's message has passed moderation. Tools do not
    run before that, because the memory tools have lasting effects.
    """

    async def tools_node(state: AgentState, writer: StreamWriter) -> dict[str, Any]:
        if cleared is not None:
            await cleared.wait()
        last = state["messages"][-1]
        calls = last.tool_calls if isinstance(last, AIMessage) else []
        outcomes = await run_tool_calls(calls, tools)
        for outcome in outcomes:
            if outcome.memory_event is not None:
                writer({"event": "memory", "data": outcome.memory_event})
        writer({"event": "status", "data": {"text": "Writing answer..."}})
        return {
            "messages": [outcome.message for outcome in outcomes],
            "tool_invocations": [
                outcome.invocation for outcome in outcomes if outcome.invocation
            ],
            "tool_rounds": 1,
        }

    return tools_node


def _check_sampled_answer(state: AgentState, response: AgentResponse) -> None:
    """Verify the answer in the background if it is sampled.

    Answers without campus data are skipped, because there is nothing to compare
    them with. The user's memory is not included in the evidence.
    """
    if not response.services_used or not is_sampled():
        return
    results = [
        _message_text(message)
        for message in state["messages"]
        if isinstance(message, ToolMessage)
    ]
    spawn(
        "answer check",
        check_answer(
            state["query"],
            response.response_text,
            "\n\n".join([state["context_data"], *results]),
            model=state["model"],
            tools=response.services_used,
        ),
    )


async def _postprocess_node(state: AgentState, writer: StreamWriter) -> dict[str, Any]:
    """Guard the final answer and emit the `map` and `done` events."""
    invocations = state["tool_invocations"]
    # maps_show_map returns no data, so it does not count as a lookup.
    lookups = [call for call in invocations if call["name"] != SHOW_MAP_TOOL_NAME]
    # Count prefetched pages as a lookup when the answer cites one of their URLs.
    if any(url.rstrip("/") in state["response_text"] for url in state["page_urls"]):
        search = {"name": SEARCH_PAGES_TOOL_NAME, "arguments": {}, "ok": True}
        lookups.append(search)

    sent = (state["preamble"] + state["response_text"]).strip()
    replaced = state["leak_detected"]
    if replaced:
        text = REFUSAL_TEXT
    elif sent:
        text, replaced = apply_output_guard(sent, PROTECTED_RULES)
    else:
        text = _NO_ANSWER_TEXT
    # Send the replacement text if nothing has been streamed.
    if not sent:
        writer({"event": "delta", "data": {"text": text}})

    # Attach the map the model requested. A refusal never includes a map.
    cmu_maps = CmuMaps() if replaced else requested_map(invocations)
    if cmu_maps.url:
        writer({"event": "map", "data": cmu_maps.model_dump()})

    response = AgentResponse(
        thought=compute_thought(lookups, text),
        action=ActionType.RETRIEVE if lookups else ActionType.RESPOND,
        services_used=list(dict.fromkeys(call["name"] for call in lookups)),
        response_text=text,
        cmu_maps=cmu_maps,
    )
    _check_sampled_answer(state, response)
    payload = response.model_dump()
    writer({"event": "done", "data": payload})
    return {"response_payload": payload}


def _build_context_node(plan: TurnPlan) -> _Node:
    """Build the node that adds the date, memory, and CMU pages to the turn."""

    async def context_node(state: AgentState, writer: StreamWriter) -> dict[str, Any]:
        context = await build_turn_context(
            plan.store,
            state["user_id"],
            state["query"],
            search_pages=plan.search_pages,
        )
        return {
            "turn_context": context.text,
            "context_data": context.data,
            "page_urls": context.page_urls,
        }

    return context_node


def _route_after_agent(state: AgentState) -> str:
    """Route to the tools node when the last message requests tool calls."""
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "postprocess"


def build_graph(
    model: ChatOpenAI, plan: TurnPlan, *, cleared: asyncio.Event | None = None
) -> CompiledStateGraph:
    """Compile the agent graph for one request.

    The agent node binds exactly the tools in the plan, and the tools node
    rejects calls to anything else.
    """
    # ty does not yet match a TypedDict against LangGraph's StateLike protocol.
    # The check still fails on ty 0.0.65. A plain TypedDict is the expected state type.
    graph = StateGraph(AgentState)  # ty: ignore[invalid-argument-type]
    graph.add_node("context", _build_context_node(plan))
    graph.add_node("agent", _build_agent_node(model, plan.tools))
    graph.add_node("tools", _build_tools_node(plan.tools, cleared))
    graph.add_node("postprocess", _postprocess_node)
    graph.add_edge(START, "context")
    graph.add_edge("context", "agent")
    graph.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"tools": "tools", "postprocess": "postprocess"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("postprocess", END)
    return graph.compile()


def _cached_system_message(prompt: str) -> SystemMessage:
    """Build the system message with a prompt cache marker.

    The tool definitions and the system prompt are the same for most requests and
    make up most of the input. The marker makes this prefix eligible for caching
    across requests. Without it, OpenAI and Anthropic models reuse the prefix only
    within one answer. OpenRouter translates the marker for each provider.
    """
    marker = {"prompt_cache_breakpoint": {"mode": "explicit"}}
    return SystemMessage(content=[{"type": "text", "text": prompt, **marker}])


def _initial_state(
    user_input: UserInput,
    message_history: list[dict[str, str]] | None,
    plan: TurnPlan,
    model: str,
    disabled_tools: list[str] | None = None,
) -> AgentState:
    """Build the initial graph state for a request."""
    prompt = build_system_prompt(
        plan.tools, disabled_tools, campus_data_available=plan.campus_data_available
    )
    messages: list[AnyMessage] = [
        _cached_system_message(prompt),
        *sanitize_history(message_history),
    ]
    return AgentState(
        messages=[*messages, HumanMessage(content=user_input.query)],
        query=user_input.query,
        model=model,
        user_id=user_input.user_id,
        turn_context="",
        context_data="",
        page_urls=[],
        context_index=len(messages),
        tool_invocations=[],
        tool_rounds=0,
        preamble="",
        response_text="",
        leak_detected=False,
        response_payload={},
    )


async def stream_agent_response(
    *,
    user_input: UserInput,
    model: str | None = None,
    message_history: list[dict[str, str]] | None = None,
    disabled_tools: list[str] | None = None,
    cleared: asyncio.Event | None = None,
) -> AsyncIterator[StreamEvent]:
    """Run the agent and yield its events as ``(event_name, data)`` tuples.

    The stream ends with a ``done`` event that carries the complete response.
    `disabled_tools` lists the tool groups the user disabled in the Surface.
    Tools do not run until `cleared` is set, if it is given.
    """
    settings = get_settings()
    # Report a missing API key as a normal response.
    if not settings.openrouter_api_key:
        text = "OPENROUTER_API_KEY is not configured."
        response = AgentResponse(
            thought=Thought(reasoning="Direct response", confidence=0.2),
            action=ActionType.RESPOND,
            response_text=text,
        )
        yield ("delta", {"text": text})
        yield ("done", response.model_dump())
        return

    # Refuse known jailbreak phrasing before loading tools or calling the model.
    if is_flagrant_injection(user_input.query):
        refusal = canned_refusal_response()
        yield ("delta", {"text": refusal.response_text})
        yield ("done", refusal.model_dump())
        return

    plan = await plan_turn(user_input, disabled_tools)
    model = model or settings.default_model
    client = chat_model(
        model,
        stream_usage=True,
        reasoning_effort=settings.chat_reasoning_effort,
        fallback=settings.fallback_model,
    )
    graph = build_graph(client, plan, cleared=cleared)
    async for chunk in graph.astream(
        _initial_state(user_input, message_history, plan, model, disabled_tools),
        {"recursion_limit": _RECURSION_LIMIT},
        stream_mode="custom",
    ):
        if isinstance(chunk, dict) and "event" in chunk:
            yield (chunk["event"], chunk.get("data", {}))


async def run_agent(
    user_input: UserInput,
    model: str | None = None,
    message_history: list[dict[str, str]] | None = None,
    disabled_tools: list[str] | None = None,
) -> AgentResponse:
    """Run the agent without moderation and return the complete response."""
    async for event, data in stream_agent_response(
        user_input=user_input,
        model=model,
        message_history=message_history,
        disabled_tools=disabled_tools,
    ):
        if event == "done":
            return AgentResponse(**data)
    raise RuntimeError("The agent finished without a response.")
