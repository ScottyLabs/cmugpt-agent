"""Unauthenticated health check."""

import time
from http import HTTPStatus

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from cmugpt.knowledge import page_index
from cmugpt.mcp_client import connection_status
from cmugpt.memory import store_is_ready, store_status
from cmugpt.settings import get_settings

router = APIRouter()

# Seconds to cache the readiness result.
_READY_TTL_SECONDS = 5.0
_ready_cache: tuple[float, bool] | None = None


@router.get("/api/health")
async def health() -> JSONResponse:
    """Report service status, the deployed commit, memory, and campus data.

    Campus data does not affect the HTTP status, because the agent still answers
    without them and an MCP outage should not fail a deployment.
    """
    # Cache the readiness result briefly to limit database queries.
    # The check queries the memory store, and this endpoint is unauthenticated.
    global _ready_cache
    now = time.monotonic()
    if _ready_cache is not None and now - _ready_cache[0] < _READY_TTL_SECONDS:
        ready = _ready_cache[1]
    else:
        ready = await store_is_ready()
        _ready_cache = (now, ready)
    memory = {**store_status(), "ready": ready}
    return JSONResponse(
        content={
            "status": "ok" if ready else "degraded",
            "commit": get_settings().commit_hash or None,
            "memory": memory,
            "campus_tools": connection_status(),
            "campus_pages": page_index().status(),
        },
        status_code=HTTPStatus.OK if ready else HTTPStatus.SERVICE_UNAVAILABLE,
    )
