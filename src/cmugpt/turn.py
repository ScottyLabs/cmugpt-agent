"""Coordinate moderation, agent execution, and memory extraction for a chat turn.

Input moderation and the agent start at the same time to shorten the wait for
the first text. The agent can load tools, retrieve context, and call the model
before moderation completes. Sending text to the user and running tools wait for
its result.
"""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from typing import Any

from .background import spawn
from .graph import StreamEvent, stream_agent_response
from .memory import ensure_store, learn
from .moderation import (
    ALLOW,
    Verdict,
    blocked_input_response,
    moderate_text,
    redacted_output_response,
)
from .schema import AgentResponse, UserInput
from .usage_limits import record_cost

logger = logging.getLogger(__name__)

# Maximum time for a whole turn, in seconds.
TURN_TIMEOUT_SECONDS = 120.0


async def _learn(user_id: str, query: str, answer: str) -> None:
    """Extract facts about the user from the exchange and record the cost."""
    cost = await learn(await ensure_store(), user_id, query, answer)
    await record_cost(user_id, cost)


def _log_verdict(subject: str, verdict: Verdict) -> None:
    """Log a moderation decision other than ALLOW."""
    logger.warning(
        "moderation: %s (%s: %s)",
        subject,
        verdict.action,
        ", ".join(verdict.categories),
    )


async def stream_turn(
    *,
    user_input: UserInput,
    model: str | None = None,
    message_history: list[dict[str, str]] | None = None,
    disabled_tools: list[str] | None = None,
) -> AsyncGenerator[StreamEvent]:
    """Run a moderated turn and yield its events, ending with ``done``.

    Closing the iterator stops the agent. Raise an exception if the agent fails
    or the turn exceeds its time limit.
    """
    started = time.monotonic()
    first_text_at: float | None = None
    cleared = asyncio.Event()
    # Events from the agent, then an exception if it failed, then None.
    events: asyncio.Queue[StreamEvent | Exception | None] = asyncio.Queue()

    async def run() -> None:
        try:
            async with asyncio.timeout(TURN_TIMEOUT_SECONDS):
                async for event in stream_agent_response(
                    user_input=user_input,
                    model=model,
                    message_history=message_history,
                    disabled_tools=disabled_tools,
                    cleared=cleared,
                ):
                    events.put_nowait(event)
        except Exception as exc:  # noqa: BLE001 - raised again by the consumer
            events.put_nowait(exc)
        events.put_nowait(None)

    agent = asyncio.create_task(run())
    try:
        verdict = await moderate_text(user_input.query)
        if verdict.action != ALLOW:
            _log_verdict("blocked input", verdict)
            blocked = blocked_input_response(verdict.action)
            yield ("delta", {"text": blocked.response_text})
            yield ("done", blocked.model_dump())
            return
        cleared.set()

        # Forward the events as they arrive, but hold back `done`.
        # The Surface stores its payload, so the answer is moderated first.
        payload: dict[str, Any] = {}
        while (event := await events.get()) is not None:
            if isinstance(event, Exception):
                raise event
            name, data = event
            if name == "done":
                payload = data
                continue
            if name == "delta" and first_text_at is None:
                first_text_at = time.monotonic()
            yield event

        answer = str(payload["response_text"])
        verdict = await moderate_text(answer)
        if verdict.action != ALLOW:
            _log_verdict("redacted reply", verdict)
            payload = redacted_output_response(verdict.action).model_dump()
        elif user_input.user_id:
            # Schedule this before `done`, because clients may disconnect after it.
            spawn("learn", _learn(user_input.user_id, user_input.query, answer))
        logger.info(
            "turn user=%s first_text=%.2fs total=%.2fs services=%s",
            (user_input.user_id or "anonymous")[:8],
            (first_text_at or time.monotonic()) - started,
            time.monotonic() - started,
            ",".join(payload["services_used"]) or "-",
        )
        yield ("done", payload)
    finally:
        # Stop the agent if the message was blocked or the client disconnected.
        # Use asyncio.wait, because gather would forward cancellations of this task.
        # Starlette cancels this task repeatedly after a client disconnects.
        # Forwarding those would interrupt the agent while it closes the model request.
        agent.cancel()
        await asyncio.wait([agent])


async def run_turn(
    *,
    user_input: UserInput,
    model: str | None = None,
    message_history: list[dict[str, str]] | None = None,
    disabled_tools: list[str] | None = None,
) -> AgentResponse:
    """Run a moderated turn and return the complete response."""
    payload: dict[str, Any] = {}
    async for name, data in stream_turn(
        user_input=user_input,
        model=model,
        message_history=message_history,
        disabled_tools=disabled_tools,
    ):
        if name == "done":
            payload = data
    return AgentResponse(**payload)
