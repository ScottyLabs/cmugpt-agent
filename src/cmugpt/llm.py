"""Create OpenRouter chat model clients and read what their requests cost.

The agent graph, memory extraction, and title generation all get their clients
here. Clients are cached by configuration, so HTTP connections are reused.
"""

from functools import lru_cache
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from .settings import get_settings

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Maximum time to wait for a response to begin, and for each later part of it.
# Without a limit, a stalled provider would hold the request open indefinitely.
REQUEST_TIMEOUT_SECONDS = 45.0

# Maximum length of a reply, including its reasoning. Typical answers use under 500.
# OpenRouter reserves the cost of the longest possible reply, so without a limit it rejects requests while the account still has credit for them.
_MAX_REPLY_TOKENS = 8_000


class _OpenRouterModel(ChatOpenAI):
    """A chat model that keeps the cost OpenRouter reports for a streamed reply.

    LangChain keeps it only for replies that are not streamed.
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
        # The daily limit then uses the actual cost instead of an estimate.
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
    """Return the number of tokens the provider reported for a reply, or 0 if none."""
    usage = getattr(reply, "usage_metadata", None) or {}
    return int(usage.get("total_tokens") or 0)


def reported_cost(reply: BaseMessage) -> float:
    """Return the cost the provider reported for a reply in US dollars, or 0 if none."""
    usage = reply.response_metadata.get("token_usage") or {}
    return float(usage.get("cost") or 0.0)
