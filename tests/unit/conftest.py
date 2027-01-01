"""Fixtures shared by the unit tests."""

import asyncio
import contextlib
import socket
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from cmugpt import openai_api, tool_cache
from cmugpt.knowledge import index


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep every test off the network and independent of earlier tests.

    The keys in a developer's .env file would otherwise start real requests, for
    example when a test runs the app and the app indexes the CMU pages.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("MCP_SERVER_URL", "")
    monkeypatch.setenv("ANSWER_CHECK_RATE", "0")
    monkeypatch.setenv("TOKEN_USAGE_DB", str(tmp_path / "usage.sqlite3"))
    monkeypatch.setattr(index, "_index", index.PageIndex())
    # The client of an earlier test belongs to an event loop that is now closed.
    monkeypatch.setattr(openai_api, "_client", None)
    tool_cache.clear()


def _free_port() -> int:
    """Return a local port that is currently unused."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def port() -> int:
    """Return a local port on which a test can start a server."""
    return _free_port()


@contextlib.asynccontextmanager
async def _serve(app: Any, port: int) -> AsyncGenerator[None]:
    """Run an ASGI app on a local port until the block exits."""
    config = uvicorn.Config(
        app, port=port, log_config=None, timeout_graceful_shutdown=0, ws="none"
    )
    server = uvicorn.Server(config)
    # Leave the signal handlers of the test process alone.
    server.capture_signals = contextlib.nullcontext  # ty: ignore[invalid-assignment]
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    try:
        yield
    finally:
        server.should_exit = True
        await task


@pytest.fixture
def serve() -> Callable[[Any, int], AbstractAsyncContextManager[None]]:
    """Return a context manager that serves an ASGI app over real HTTP."""
    return _serve
