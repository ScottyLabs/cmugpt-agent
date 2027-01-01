"""Unit tests for answer verification, the tool result cache, and reported costs."""

import logging
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolCall
from langchain_core.tools import StructuredTool, ToolException

from cmugpt import answer_check, tool_cache
from cmugpt.llm import chat_model, reported_cost
from cmugpt.tool_execution import run_tool_calls


class FakeChecker:
    """Return a fixed reply and keep the messages it received."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.messages: list[Any] = []

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.messages = messages
        return AIMessage(content=self.reply)


async def test_check_logs_the_kinds_but_not_the_text(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    reply = """```json
    {"unsupported": [{"claim": "Ana lives in Mudge", "kind": "person"},
                     {"claim": "opens at 5", "kind": "hours"},
                     {"claim": "?", "kind": "unknown"}]}
    ```"""
    monkeypatch.setattr(answer_check, "chat_model", lambda *_, **__: FakeChecker(reply))
    with caplog.at_level(logging.INFO):
        await answer_check.check_answer("q", "a", "data", model="m", tools=["eats_a"])
    assert "unsupported=hours:1,other:1,person:1" in caplog.text
    assert "Ana" not in caplog.text


@pytest.mark.parametrize(("rate", "sampled"), [("0", False), ("1", True)])
def test_sample_rate(monkeypatch: pytest.MonkeyPatch, rate: str, sampled: bool) -> None:
    monkeypatch.setenv("ANSWER_CHECK_RATE", rate)
    assert answer_check.is_sampled() is sampled


class FlakyTool:
    """A tool that counts its calls and can be switched to fail."""

    def __init__(self, name: str) -> None:
        self.calls = 0
        self.failing = False
        self.tool = StructuredTool.from_function(
            coroutine=self._run, name=name, description=name
        )

    async def _run(self, query: str = "") -> str:
        self.calls += 1
        if self.failing:
            raise ToolException("service is down")
        return f"result {self.calls}"

    async def use(self) -> tuple[str, bool]:
        call = ToolCall(name=self.tool.name, args={"query": "x"}, id="1")
        [outcome] = await run_tool_calls([call], [self.tool])
        assert outcome.invocation is not None
        return str(outcome.message.content), outcome.invocation["ok"]


def _age_results(monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Make every stored result older."""
    now = tool_cache.time.time
    monkeypatch.setattr(tool_cache.time, "time", lambda: now() + seconds)


async def test_recent_result_is_reused() -> None:
    flaky = FlakyTool("courses_a")
    assert "result 1" in (await flaky.use())[0]
    assert "result 1" in (await flaky.use())[0]
    assert flaky.calls == 1


async def test_saved_result_replaces_a_failed_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flaky = FlakyTool("courses_a")
    await flaky.use()
    flaky.failing = True
    _age_results(monkeypatch, 2 * 3600)
    text, ok = await flaky.use()
    assert ok and "result 1" in text and "may be out of date" in text


async def test_bus_arrivals_are_never_served_late(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flaky = FlakyTool("bus_a")
    await flaky.use()
    flaky.failing = True
    _age_results(monkeypatch, 60)
    text, ok = await flaky.use()
    assert not ok and "result 1" not in text


async def test_cache_keeps_a_limited_number_of_results() -> None:
    for number in range(tool_cache._MAX_RESULTS + 5):
        tool_cache.store("eats_a", {"n": number}, "x")
    assert len(tool_cache._results) == tool_cache._MAX_RESULTS
    assert tool_cache.fresh("eats_a", {"n": 0}) is None


def test_cost_of_a_streamed_reply_is_kept() -> None:
    model = chat_model("test/model", stream_usage=True)
    chunk = {
        "choices": [],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "cost": 0.0004,
        },
    }
    usage = model._convert_chunk_to_generation_chunk(chunk, AIMessageChunk, None)
    assert usage is not None
    reply = AIMessageChunk(content="Hi") + usage.message
    assert reported_cost(reply) == 0.0004
    assert reported_cost(AIMessage(content="Hi")) == 0.0


def test_reply_length_is_limited() -> None:
    payload = chat_model("test/model")._get_request_payload([HumanMessage("Hi")])
    assert payload["max_completion_tokens"] == 8_000
