"""Create OpenRouter chat clients and extract model usage costs.

The agent graph, answer verification, memory extraction, and title generation
use these clients. They are cached by configuration to reuse HTTP connections.
"""

from functools import lru_cache
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from .settings import get_settings

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Maximum time to wait for a response to start and for each later chunk, in seconds.
# Without a limit, a stalled provider would hold the request open indefinitely.
REQUEST_TIMEOUT_SECONDS = 45.0

# Maximum reply length in tokens, including reasoning. Typical answers use under 500.
# OpenRouter reserves credit for the longest possible reply.
# Without a limit, it rejects requests that the remaining credit could still cover.
_MAX_REPLY_TOKENS = 8_000


class _OpenRouterModel(ChatOpenAI):
    """Chat model that preserves the cost OpenRouter reports for streamed replies.

    LangChain preserves it only for replies that are not streamed.
    """

    def _convert_chunk_to_generation_chunk(
        self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        usage = chunk.get("usage")
        if generation is not None and usage and usage.get("cost") is not None:
            generation.message.response_metadata["token_usage"] = {
                "cost": float(usage["cost"])
            }
        return generation


@lru_cache(maxsize=32)
def _build(
    model: str,
    key: str,
    temperature: float | None,
    stream_usage: bool,
    reasoning_effort: str,
    fallback: str,
) -> ChatOpenAI:
    """Build and cache a client for one configuration."""
    extra: dict[str, Any] = {}
    body: dict[str, Any] = {}
    if stream_usage:
        # Request the usage in the final streamed chunk.
        # The daily limit then uses the reported cost instead of an estimate.
        extra["stream_usage"] = True
    if reasoning_effort:
        body["reasoning"] = {"effort": reasoning_effort}
    if fallback:
        # OpenRouter tries the models in order until one of them responds.
        body["models"] = [model, fallback]
    if body:
        extra["extra_body"] = body
    return _OpenRouterModel(
        model=model,
        api_key=SecretStr(key),
        base_url=OPENROUTER_BASE_URL,
        temperature=temperature,
        max_completion_tokens=_MAX_REPLY_TOKENS,
        timeout=REQUEST_TIMEOUT_SECONDS,
        stream_chunk_timeout=REQUEST_TIMEOUT_SECONDS,
        **extra,
    )


def chat_model(
    model: str,
    *,
    temperature: float | None = None,
    stream_usage: bool = False,
    reasoning_effort: str = "",
    fallback: str = "",
) -> ChatOpenAI:
    """Return a cached client for `model` that uses the current API key.

    `reasoning_effort` is an OpenRouter level such as "low" or "none". If empty,
    the model uses its own default. `fallback` names the model that OpenRouter
    uses when `model` is unavailable.

    The key is read on each call and is part of the cache key, so a rotated
    OPENROUTER_API_KEY takes effect without a restart.
    """
    return _build(
        model,
        get_settings().openrouter_api_key,
        temperature,
        stream_usage,
        reasoning_effort,
        fallback if fallback != model else "",
    )


def reported_tokens(reply: BaseMessage) -> int:
    """Return the provider-reported token count of a reply, or 0 if missing."""
    usage = getattr(reply, "usage_metadata", None) or {}
    return int(usage.get("total_tokens") or 0)


def reported_cost(reply: BaseMessage) -> float:
    """Return the provider-reported cost of a reply in USD, or 0 if missing."""
    usage = reply.response_metadata.get("token_usage") or {}
    return float(usage.get("cost") or 0.0)
