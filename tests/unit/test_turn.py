"""Unit tests for moderated turns, with a stubbed agent and moderation check."""

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from typing import Any

import pytest
from langchain_core.messages import AIMessageChunk

from cmugpt import background, graph, moderation, turn
from cmugpt.api.server import app
from cmugpt.moderation import ALLOW, REDACTED_RESPONSE, REFUSAL_RESPONSE, Verdict
from cmugpt.schema import ActionType, AgentResponse, Thought, UserInput

ANSWER = "Hunt is open."


class StubAgent:
    """Stand in for stream_agent_response and record what it was allowed to do."""

    def __init__(self, delay: float = 0.0, error: Exception | None = None) -> None:
        self.delay = delay
        self.error = error
        self.tool_ran = False
        self.cancelled = False

    async def __call__(
        self, *, cleared: asyncio.Event, **_: Any
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        try:
            yield ("status", {"text": "Checking CMU tools..."})
            await cleared.wait()
            self.tool_ran = True
            await asyncio.sleep(self.delay)
            if self.error is not None:
                raise self.error
            yield ("delta", {"text": ANSWER})
            response = AgentResponse(
                thought=Thought(reasoning="stub", confidence=0.9),
                action=ActionType.RESPOND,
                response_text=ANSWER,
            )
            yield ("done", response.model_dump())
        except asyncio.CancelledError:
            self.cancelled = True
            raise


@pytest.fixture
def learned(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record answers passed to memory extraction."""
    answers: list[str] = []

    async def record(_user_id: str, _query: str, answer: str) -> None:
        answers.append(answer)

    monkeypatch.setattr(turn, "_learn", record)
    return answers


def use(
    monkeypatch: pytest.MonkeyPatch, agent: StubAgent, **verdicts: tuple[float, str]
) -> None:
    """Stub the agent and moderation, with a (delay, action) pair per subject."""

    async def moderate(text: str) -> Verdict:
        delay, action = verdicts.get(
            "output" if text == ANSWER else "input", (0, ALLOW)
        )
        await asyncio.sleep(delay)
        return Verdict(action, [])

    monkeypatch.setattr(turn, "stream_agent_response", agent)
    monkeypatch.setattr(turn, "moderate_text", moderate)


async def collect(user_id: str | None = "u1") -> list[tuple[str, dict[str, Any]]]:
    user_input = UserInput(query="is hunt open", user_id=user_id)
    events = [event async for event in turn.stream_turn(user_input=user_input)]
    await background.drain()
    return events


async def test_events_are_forwarded_in_order(
    monkeypatch: pytest.MonkeyPatch, learned: list[str]
) -> None:
    use(monkeypatch, StubAgent())
    assert [name for name, _ in await collect()] == ["status", "delta", "done"]
    assert learned == [ANSWER]


async def test_flagged_message_reaches_neither_the_user_nor_the_tools(
    monkeypatch: pytest.MonkeyPatch, learned: list[str]
) -> None:
    agent = StubAgent()
    # The check finishes long after the agent is ready to run a tool.
    use(monkeypatch, agent, input=(0.1, "refuse"))
    events = await collect()
    assert [name for name, _ in events] == ["delta", "done"]
    assert events[-1][1]["response_text"] == REFUSAL_RESPONSE
    assert agent.cancelled and not agent.tool_ran
    assert learned == []


async def test_moderation_runs_while_the_agent_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def agent(**_: Any) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        await asyncio.sleep(0.2)
        yield ("done", {"response_text": ANSWER, "services_used": []})

    use(monkeypatch, StubAgent(), input=(0.2, ALLOW))
    monkeypatch.setattr(turn, "stream_agent_response", agent)
    started = time.perf_counter()
    await collect(user_id=None)
    assert time.perf_counter() - started < 0.35


async def test_flagged_answer_is_redacted_and_not_learned(
    monkeypatch: pytest.MonkeyPatch, learned: list[str]
) -> None:
    use(monkeypatch, StubAgent(), output=(0, "refuse"))
    events = await collect()
    assert events[-1][1]["response_text"] == REDACTED_RESPONSE
    assert learned == []


async def test_agent_failure_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, StubAgent(error=ValueError("boom")))
    with pytest.raises(ValueError, match="boom"):
        await collect()


async def test_turn_has_a_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    use(monkeypatch, StubAgent(delay=60))
    monkeypatch.setattr(turn, "TURN_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(TimeoutError):
        await collect()


async def test_closing_the_stream_stops_the_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = StubAgent(delay=60)
    use(monkeypatch, agent)
    events = turn.stream_turn(user_input=UserInput(query="is hunt open"))
    await anext(events)
    await events.aclose()
    assert agent.cancelled


async def test_client_disconnect_stops_the_model(
    monkeypatch: pytest.MonkeyPatch,
    serve: Callable[[Any, int], AbstractAsyncContextManager[None]],
    port: int,
) -> None:
    """Test cancellation from the client socket through to the model request."""
    stopped = asyncio.Event()

    class EndlessModel:
        def bind_tools(self, _tools: Any, **_: Any) -> Any:
            return self

        async def astream(self, _messages: Any) -> AsyncIterator[AIMessageChunk]:
            try:
                while True:
                    yield AIMessageChunk(content="more and more words ")
                    await asyncio.sleep(0.01)
            finally:
                stopped.set()

    monkeypatch.setattr(graph, "chat_model", lambda *_, **__: EndlessModel())
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("MCP_SERVER_URL", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("AGENT_SHARED_SECRET", "")
    monkeypatch.setenv("AGENT_ALLOW_UNAUTHENTICATED", "1")
    body = b'{"query": "write a long essay"}'
    async with serve(app, port):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            b"POST /agent/respond/stream HTTP/1.1\r\nHost: test\r\n"
            b"Content-Length: %d\r\n\r\n%s" % (len(body), body)
        )
        await reader.readuntil(b"event: delta")
        assert not stopped.is_set()
        writer.close()
        async with asyncio.timeout(1):
            await stopped.wait()


async def test_same_text_is_moderated_once(monkeypatch: pytest.MonkeyPatch) -> None:
    checks: list[str] = []

    async def classify(text: str) -> Verdict | None:
        checks.append(text)
        await asyncio.sleep(0.01)
        return None if text == "failing" else Verdict("refuse", ["x"])

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-000")
    monkeypatch.setattr(moderation, "_classify", classify)
    monkeypatch.setattr(moderation, "_verdicts", {})
    # The chat title and the answer check the first message at the same time.
    verdicts = await asyncio.gather(
        moderation.moderate_text("hello"), moderation.moderate_text(" hello ")
    )
    assert [verdict.action for verdict in verdicts] == ["refuse", "refuse"]
    assert checks == ["hello"]

    # A failed check allows the text and is not reused.
    for _ in range(2):
        assert (await moderation.moderate_text("failing")).action == ALLOW
    assert checks == ["hello", "failing", "failing"]
