"""Authentication and request checks shared by the routes."""

import json
import secrets
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from cmugpt.settings import get_settings

# Maximum request body size. Uvicorn sets no default limit.
# The Surface sends up to 200 messages of up to 8,000 characters each.
_MAX_BODY_BYTES = 4 * 1024 * 1024


# Bearer token authentication for the agent and memory routes.
# With auto_error=False, require_shared_secret handles a missing header.
# The response then uses the standard error format.
_bearer_scheme = HTTPBearer(auto_error=False)


def require_shared_secret(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),  # noqa: B008 - Depends() as a default is FastAPI's convention
) -> None:
    """Require a bearer token that matches AGENT_SHARED_SECRET.

    If no secret is configured, reject requests with HTTP 503. The
    AGENT_ALLOW_UNAUTHENTICATED opt-in permits them outside production.
    """
    settings = get_settings()
    expected = settings.agent_shared_secret
    # Without a configured secret, reject requests unless the local opt-in is set.
    if not expected:
        if settings.agent_allow_unauthenticated and not settings.is_production:
            return
        raise HTTPException(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            detail="Authentication is not configured.",
        )
    # Require a bearer token that matches the secret.
    token_ok = (
        creds is not None
        and creds.scheme.lower() == "bearer"
        # Compare in constant time to avoid leaking the secret through response timing.
        and secrets.compare_digest(
            creds.credentials.encode("utf-8"), expected.encode("utf-8")
        )
    )
    if not token_ok:
        raise HTTPException(
            status_code=HTTPStatus.UNAUTHORIZED,
            detail="Invalid or missing bearer token.",
        )


async def read_json_object(request: Request) -> Mapping[str, Any]:
    """Read the request body as a JSON object.

    Enforce the size limit while reading the body, including chunked requests
    without a Content-Length header. Raise HTTP 413 if the body is too large and
    HTTP 400 if it is not a JSON object.
    """
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > _MAX_BODY_BYTES:
            raise HTTPException(
                status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                detail=f"Request body must be at most {_MAX_BODY_BYTES} bytes.",
            )
    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be a valid JSON object.",
        ) from exc
    if not isinstance(payload, Mapping):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be a JSON object.",
        )
    return payload
