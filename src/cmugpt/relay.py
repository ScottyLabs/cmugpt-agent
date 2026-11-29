"""Relay that forwards embedding and moderation requests to OpenAI.

Only the production deployment stores the OpenAI API key. Staging and preview
deployments authenticate with a relay token and send their embedding and
moderation requests through the production relay.

The relay accepts only the endpoints and models that the agent uses. It also
limits the request rate and the volume of embedding requests across all clients.
Accepted requests are forwarded to OpenAI with the production API key.

Relay instances in staging and previews do not have the API key. They serve the
health endpoint and reject all other requests.
"""

import json
import logging
import secrets
import time
from collections import deque
from http import HTTPStatus

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from cmugpt.settings import get_settings

logger = logging.getLogger(__name__)

# OpenAI API base URL.
# The relay forwards requests only to this host.
_UPSTREAM_URL = "https://api.openai.com/v1"

# Endpoints the relay forwards and the models allowed on each.
_ALLOWED_MODELS = {
    "embeddings": frozenset({"text-embedding-3-large"}),
    "moderations": frozenset({"omni-moderation-latest"}),
}

# Maximum request body size in bytes for each endpoint.
# The embedding limit fits a query at the agent's 8,000-character limit.
# Such a query can reach about 100 KiB as token arrays, depending on its script.
# Moderation is free, so it keeps the agent's 256 KiB request limit.
_MAX_BODY_BYTES = {
    "embeddings": 128 * 1024,
    "moderations": 256 * 1024,
}

# Embedding bytes the relay forwards per rate-limit window, across all clients.
# Embeddings are the only billed requests, so this limit caps the relay's cost.
_EMBEDDING_BYTES_PER_WINDOW = 256 * 1024

_TIMEOUT_SECONDS = 30.0
_RATE_WINDOW_SECONDS = 60.0

# Requests forwarded within the current rate-limit window, as (time, endpoint, size).
_recent: deque[tuple[float, str, int]] = deque()

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def _error(status: int, message: str) -> JSONResponse:
    """Return an error response in the format that OpenAI clients parse."""
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": "relay_error"}},
    )


def is_enabled() -> bool:
    """Return whether this relay instance may forward requests to OpenAI.

    Forwarding requires the OpenAI API key and the relay token. An instance with
    OPENAI_BASE_URL set belongs to staging or a preview, so it never forwards.
    """
    settings = get_settings()
    return bool(
        settings.openai_api_key
        and settings.openai_relay_token
        and not settings.openai_base_url
    )


def _has_valid_token(request: Request) -> bool:
    """Return whether the Authorization header contains the relay token."""
    expected = get_settings().openai_relay_token
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    # Compare in constant time to avoid leaking the token through response timing.
    return (
        scheme.lower() == "bearer"
        and bool(token)
        and secrets.compare_digest(token.encode("utf-8"), expected.encode("utf-8"))
    )


def _take_rate_slot(endpoint: str, size: int) -> bool:
    """Reserve a slot in the rate-limit window, or return False if a limit is reached.

    The window limits the number of forwarded requests and the total size of the
    embedding requests among them.
    """
    now = time.monotonic()
    while _recent and now - _recent[0][0] >= _RATE_WINDOW_SECONDS:
        _recent.popleft()
    if len(_recent) >= get_settings().relay_requests_per_minute:
        return False
    if endpoint == "embeddings":
        used = sum(length for _, kind, length in _recent if kind == "embeddings")
        if used + size > _EMBEDDING_BYTES_PER_WINDOW:
            return False
    _recent.append((now, endpoint, size))
    return True


def _upstream_client() -> httpx.AsyncClient:
    """Return the HTTP client for OpenAI requests."""
    return httpx.AsyncClient(timeout=_TIMEOUT_SECONDS)


@app.get("/api/health")
async def health() -> JSONResponse:
    """Report that the relay is running and whether it forwards requests.

    The endpoint does not contact OpenAI, so an OpenAI outage cannot fail a deploy.
    """
    return JSONResponse({"status": "ok", "forwarding": is_enabled()})


@app.post("/v1/{endpoint}")
async def forward(endpoint: str, request: Request) -> Response:
    """Forward one embedding or moderation request to OpenAI."""
    allowed_models = _ALLOWED_MODELS.get(endpoint)
    if allowed_models is None:
        return _error(HTTPStatus.NOT_FOUND, "The relay does not forward this endpoint.")
    if not is_enabled():
        return _error(HTTPStatus.SERVICE_UNAVAILABLE, "The relay is not configured.")
    if not _has_valid_token(request):
        return _error(HTTPStatus.UNAUTHORIZED, "Invalid or missing relay token.")

    # Reject oversized bodies before parsing them.
    max_body_bytes = _MAX_BODY_BYTES[endpoint]
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > max_body_bytes:
        return _error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body is too large.")
    body = await request.body()
    if len(body) > max_body_bytes:
        return _error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body is too large.")
    try:
        payload = json.loads(body)
    except ValueError:
        return _error(HTTPStatus.BAD_REQUEST, "Request body must be JSON.")
    if not isinstance(payload, dict) or payload.get("model") not in allowed_models:
        return _error(HTTPStatus.BAD_REQUEST, "The relay does not forward this model.")

    if not _take_rate_slot(endpoint, len(body)):
        return _error(HTTPStatus.TOO_MANY_REQUESTS, "The relay rate limit was reached.")

    # Forward the request body unchanged, authenticated with the production API key.
    try:
        async with _upstream_client() as client:
            upstream = await client.post(
                f"{_UPSTREAM_URL}/{endpoint}",
                content=body,
                headers={
                    "Authorization": f"Bearer {get_settings().openai_api_key}",
                    "Content-Type": "application/json",
                },
            )
    except httpx.HTTPError as exc:
        # Log only the exception type, because its message can include request details.
        logger.warning("relay: %s request failed (%s)", endpoint, type(exc).__name__)
        return _error(HTTPStatus.BAD_GATEWAY, "OpenAI could not be reached.")

    if upstream.is_success:
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            media_type="application/json",
        )
    # Replace OpenAI's error body, which can include part of the API key.
    logger.warning("relay: OpenAI returned %s for %s", upstream.status_code, endpoint)
    status = upstream.status_code if 400 <= upstream.status_code < 500 else 502
    return _error(status, "OpenAI rejected the request.")


def main() -> None:
    """Run the relay with uvicorn."""
    # Configure the root logger so that cmugpt.* loggers produce output.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    uvicorn.run(app, host="0.0.0.0", port=get_settings().port)


if __name__ == "__main__":
    main()
