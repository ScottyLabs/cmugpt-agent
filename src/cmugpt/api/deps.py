"""Authentication and request checks shared by the routes."""

import secrets
from http import HTTPStatus

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from cmugpt.settings import get_settings

# Maximum request body size. Uvicorn sets no default limit.
_MAX_BODY_BYTES = 256 * 1024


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


def reject_oversized_body(request: Request) -> None:
    """Reject requests whose Content-Length exceeds the body size limit.

    Call this before parsing the body.
    """
    length = request.headers.get("content-length")
    if length is not None and length.isdigit() and int(length) > _MAX_BODY_BYTES:
        raise HTTPException(
            status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            detail=f"Request body must be at most {_MAX_BODY_BYTES} bytes.",
        )
