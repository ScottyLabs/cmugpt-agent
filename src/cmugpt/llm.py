"""Create OpenRouter chat model clients.

The agent graph, memory extraction, and title generation all get their clients
here. Clients are cached by configuration, so HTTP connections are reused.
"""

from functools import lru_cache
from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from .settings import get_settings

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@lru_cache(maxsize=32)
def _build(
    model: str,
    key: str,
    temperature: float | None,
    stream_usage: bool,
    reasoning_off: bool,
) -> ChatOpenAI:
    """Build and cache a client for one configuration."""
    extra: dict[str, Any] = {}
    if stream_usage:
        # Request token usage in the final streamed chunk.
        # The daily budget then records actual usage instead of an estimate.
        extra["stream_usage"] = True
    if reasoning_off:
        # Disable reasoning for short replies such as chat titles.
        extra["extra_body"] = {"reasoning": {"enabled": False}}
    return ChatOpenAI(
        model=model,
        api_key=SecretStr(key),
        base_url=OPENROUTER_BASE_URL,
        temperature=temperature,
        **extra,
    )


def chat_model(
    model: str,
    *,
    temperature: float | None = None,
    stream_usage: bool = False,
    reasoning_off: bool = False,
) -> ChatOpenAI:
    """Return a cached client for `model` that uses the current API key.

    The key is read on each call and is part of the cache key, so a rotated
    OPENROUTER_API_KEY takes effect without a restart.
    """
    key = get_settings().openrouter_api_key
    return _build(model, key, temperature, stream_usage, reasoning_off)
