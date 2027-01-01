"""Tests for the shared MCP connection against a real server on a local port."""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager
from typing import Any

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from mcp.server.fastmcp import FastMCP

from cmugpt import mcp_client, mcp_tools
from cmugpt.mcp_client import McpConnection

Serve = Callable[[Any, int], AbstractAsyncContextManager[None]]


def mcp_app(log: list[str]) -> Any:
    """Build an MCP server that logs the sessions and calls it receives."""
    server = FastMCP("test")

    @server.tool(name="eats_echo")
    async def echo(text: str) -> str:
        """Repeat the text."""
        log.append(text)
        return f"echo {text}"

    @server.tool(name="guide_refresh_index")
    async def refresh() -> str:
        """Rebuild the index."""
        return "done"

    app = server.streamable_http_app()

    async def count_sessions(scope: Any, receive: Any, send: Any) -> None:
        # Only the first request of a session has no session id.
        if scope["type"] == "http" and not any(
            name == b"mcp-session-id" for name, _ in scope["headers"]
        ):
            log.append("session")
        await app(scope, receive, send)

    return count_sessions


@pytest.fixture
async def connection(port: int) -> AsyncIterator[McpConnection]:
    """Return a connection to a local port on which a test can start a server."""
    connection = McpConnection(f"http://127.0.0.1:{port}/mcp")
    yield connection
    await connection.close()


async def call(tool: BaseTool, text: str) -> str:
    message = await tool.ainvoke(
        {"name": tool.name, "args": {"text": text}, "id": "1", "type": "tool_call"}
    )
    assert isinstance(message, ToolMessage)
    return str(message.text)


async def test_calls_share_one_session(
    connection: McpConnection, serve: Serve, port: int
) -> None:
    log: list[str] = []
    async with serve(mcp_app(log), port):
        tool = next(t for t in await connection.tools() if t.name == "eats_echo")
        results = await asyncio.gather(*(call(tool, str(i)) for i in range(5)))
        assert results == [f"echo {i}" for i in range(5)]
        assert log.count("session") == 1
        assert connection.status() == {
            "configured": True,
            "connected": True,
            "count": 2,
        }
        await connection.close()


async def test_tools_keep_working_after_the_server_restarts(
    connection: McpConnection, serve: Serve, port: int
) -> None:
    async with serve(mcp_app([]), port):
        tool = next(t for t in await connection.tools() if t.name == "eats_echo")
        assert await call(tool, "first") == "echo first"
    log: list[str] = []
    async with serve(mcp_app(log), port):
        # The new server does not recognize the old session.
        assert await call(tool, "second") == "echo second"
        assert log == ["session", "second"]
        await connection.close()


async def test_unreachable_server_is_not_retried_for_every_request(
    connection: McpConnection, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert await connection.tools() == []
    attempts = 0

    async def connect() -> Any:
        nonlocal attempts
        attempts += 1

    monkeypatch.setattr(connection, "_connect", connect)
    assert await connection.tools() == []
    assert attempts == 0
    assert connection.status()["connected"] is False


async def test_silent_server_does_not_block(
    connection: McpConnection, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def ignore(_reader: Any, writer: asyncio.StreamWriter) -> None:
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(30)
        writer.close()

    monkeypatch.setattr(mcp_client, "CONNECT_TIMEOUT_SECONDS", 0.1)
    server = await asyncio.start_server(ignore, "127.0.0.1", port)
    async with asyncio.timeout(2):
        assert await connection.tools() == []
    server.close()


async def test_old_tool_list_is_served_while_it_refreshes(
    connection: McpConnection, serve: Serve, port: int
) -> None:
    async with serve(mcp_app([]), port):
        tools = await connection.tools()
        connection._tools_expire_at = 0.0
        assert await connection.tools() is tools
        assert connection._refreshing is not None
        await connection._refreshing
        assert await connection.tools() is not tools
        await connection.close()


async def test_maintenance_tools_are_not_offered(
    connection: McpConnection,
    serve: Serve,
    port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mcp_tools, "get_connection", lambda: connection)
    async with serve(mcp_app([]), port):
        tools = await mcp_tools.load_campus_tools()
        assert [tool.name for tool in tools] == ["eats_echo"]
        await connection.close()
