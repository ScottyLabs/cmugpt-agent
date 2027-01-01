"""Run one chat turn: moderation, the agent, and learning from the exchange.

The agent starts at the same time as the moderation check, so the check adds no
delay unless it takes longer than the model's first words. Nothing is sent to
the user, and no tool runs, until the user's message has passed.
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
    """Store the facts that the exchange reveals about the user."""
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
        # asyncio.wait does not pass on a cancellation of this task, whereas gather would. After a disconnect, Starlette cancels this task repeatedly, which would interrupt the agent while it stops the model.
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
