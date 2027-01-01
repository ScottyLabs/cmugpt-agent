"""Send moderation and embedding requests to OpenAI or the configured relay."""

import asyncio
from typing import Any

import httpx

from .settings import get_settings

_OPENAI_URL = "https://api.openai.com/v1"

# Time to keep an idle connection open, in seconds.
# A new connection would roughly double the time of a short request.
_KEEPALIVE_SECONDS = 120.0

# Shared HTTP client and the event loop it belongs to.
_client: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient] | None = None


def _shared_client() -> httpx.AsyncClient:
    """Return the HTTP client for the running event loop."""
    global _client
    loop = asyncio.get_running_loop()
    if _client is None or _client[0] is not loop:
        limits = httpx.Limits(keepalive_expiry=_KEEPALIVE_SECONDS)
        _client = (loop, httpx.AsyncClient(limits=limits))
    return _client[1]


async def close_client() -> None:
    """Close the shared HTTP client."""
    global _client
    client, _client = _client, None
    if client is not None:
        await client[1].aclose()


def base_url() -> str:
    """Return the address of OpenAI or of the configured relay."""
    return get_settings().openai_base_url.rstrip("/") or _OPENAI_URL


async def post(
    endpoint: str, payload: dict[str, Any], *, timeout: float
) -> httpx.Response:
    """Send a JSON request to an endpoint such as "moderations"."""
    return await _shared_client().post(
        f"{base_url()}/{endpoint}",
        headers={"Authorization": f"Bearer {get_settings().openai_api_key}"},
        json=payload,
        timeout=timeout,
    )
