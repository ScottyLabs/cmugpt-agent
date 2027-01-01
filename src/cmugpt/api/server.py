"""FastAPI application setup: lifespan, CORS, error responses, and routers."""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from cmugpt.background import drain, spawn
from cmugpt.knowledge import start_indexing, stop_indexing
from cmugpt.mcp_client import close_connection
from cmugpt.mcp_tools import load_campus_tools
from cmugpt.memory import close_store, setup_store
from cmugpt.openai_api import close_client
from cmugpt.settings import get_settings

from .routes import agent, health, memory, preview

logger = logging.getLogger(__name__)


def _validate_runtime_configuration() -> None:
    """Validate the production configuration at startup.

    In production, raise RuntimeError if unauthenticated access is enabled, if
    the database URL or shared secret is missing, or if the secret is shorter
    than 32 characters.
    """
    settings = get_settings()
    if not settings.is_production:
        return
    if settings.agent_allow_unauthenticated:
        raise RuntimeError("AGENT_ALLOW_UNAUTHENTICATED cannot be set in production.")
    required = {
        "DATABASE_URL": settings.database_url,
        "AGENT_SHARED_SECRET": settings.agent_shared_secret,
    }
    missing = [name for name, value in required.items() if not value.strip()]
    if missing:
        raise RuntimeError(
            "Production configuration is missing required environment "
            f"variable(s): {', '.join(missing)}. Refusing to start with "
            "non-durable or unauthenticated user memory."
        )
    secret = settings.agent_shared_secret
    if secret != secret.strip():
        raise RuntimeError(
            "AGENT_SHARED_SECRET cannot have leading or trailing whitespace."
        )
    if len(secret) < 32:
        raise RuntimeError(
            "AGENT_SHARED_SECRET must be at least 32 characters in production."
        )


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncGenerator[None]:
    """Open the shared connections on startup and close them on shutdown.

    Shutdown waits for pending background tasks, such as memory extraction,
    before it closes the connections they use.
    """
    _validate_runtime_configuration()
    # Log a warning when the protected routes are open or unavailable.
    settings = get_settings()
    if not settings.agent_shared_secret:
        if settings.agent_allow_unauthenticated:
            logger.warning(
                "AGENT_ALLOW_UNAUTHENTICATED is set: /agent/* and /memory/* "
                "accept requests without a bearer token. Local development only."
            )
        else:
            logger.error(
                "AGENT_SHARED_SECRET is not set: /agent/* and /memory/* will "
                "refuse every request until it is configured."
            )
    await setup_store()
    # Load the campus tools now so that the first user does not wait for them.
    # An MCP outage must not stop the service from starting.
    spawn("load campus tools", load_campus_tools())
    start_indexing()
    try:
        yield
    finally:
        await stop_indexing()
        await drain()
        await close_connection()
        await close_client()
        await close_store()


app = FastAPI(lifespan=_lifespan)

# CORS only restricts browser requests from other origins.
# Access control is the bearer token check in deps.py.
_allowed_origins = get_settings().allowed_origin_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.exception_handler(HTTPException)
async def _http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    """Return the error under both `error` and `detail` for client compatibility."""
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": detail, "detail": detail},
    )


app.include_router(health.router)
app.include_router(agent.router)
app.include_router(memory.router)
app.include_router(preview.router)


def main() -> None:
    """Run the service with uvicorn."""
    # Configure the root logger so that cmugpt.* loggers produce output.
    # Uvicorn configures only its own loggers.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    port = get_settings().port
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
