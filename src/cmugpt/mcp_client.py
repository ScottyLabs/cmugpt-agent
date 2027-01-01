"""Share one connection to the CMU MCP server between all requests.

Opening an MCP session takes several round trips, so a session per tool call
would add more than a second to each call. This module keeps one session open,
reopens it after a failure, and refreshes the tool list in the background.
"""

import asyncio
import logging
import time
from typing import Any, cast

import anyio
import httpx
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.sessions import create_session
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession
from mcp.shared.exceptions import McpError
from mcp.types import (
    CONNECTION_CLOSED,
    CallToolResult,
    ListToolsResult,
    PaginatedRequestParams,
)

from .settings import get_settings

logger = logging.getLogger(__name__)

# Maximum time to open a session, and to list its tools, in seconds.
CONNECT_TIMEOUT_SECONDS = 5.0
# Time to wait after a failed connection before trying again.
# Requests during this time continue without campus tools instead of waiting.
RETRY_DELAY_SECONDS = 15.0
# Age at which the tool list is refreshed in the background.
TOOLS_TTL_SECONDS = 300.0

# Time to keep an idle HTTP connection open.
# The httpx default of 5 seconds would close it between most user messages.
_KEEPALIVE_SECONDS = 120.0

# Error code the MCP client reports when the server no longer knows the session.
# The server forgets its sessions when it restarts.
_SESSION_TERMINATED = 32600


class McpUnavailableError(Exception):
    """Raised when the MCP server cannot be reached."""


def _http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx.Timeout | None = None,
    auth: httpx.Auth | None = None,
) -> httpx.AsyncClient:
    """Return an HTTP client that keeps idle connections open between turns."""
    return httpx.AsyncClient(
        headers=headers,
        timeout=timeout,
        auth=auth,
        limits=httpx.Limits(
            max_connections=50,
            max_keepalive_connections=10,
            keepalive_expiry=_KEEPALIVE_SECONDS,
        ),
    )


def _is_session_failure(exc: Exception) -> bool:
    """Return whether the error means the session is unusable.

    Errors that concern one call, such as invalid arguments, leave the session
    open because other requests share it.
    """
    if isinstance(exc, McpError):
        return exc.error.code in (CONNECTION_CLOSED, _SESSION_TERMINATED)
    return isinstance(exc, anyio.ClosedResourceError | anyio.BrokenResourceError)


class McpConnection:
    """A connection to one MCP server that reopens its session when needed.

    Tools returned by `tools` call the server through this object, so they keep
    working after the session has been replaced.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        self.loop = asyncio.get_running_loop()
        self._session: ClientSession | None = None
        self._holder: asyncio.Task[None] | None = None
        self._connecting: asyncio.Task[ClientSession] | None = None
        self._refreshing: asyncio.Task[None] | None = None
        self._tools: list[BaseTool] = []
        self._tools_expire_at = 0.0
        self._retry_at = 0.0

    # Session lifecycle.

    async def _hold_session(self, ready: asyncio.Future[ClientSession]) -> None:
        """Open a session and keep it open until this task is cancelled.

        The MCP client must be entered and exited in the same task, so each
        session belongs to one of these tasks.
        """
        session: ClientSession | None = None
        try:
            async with create_session(
                {
                    "transport": "streamable_http",
                    "url": self.url,
                    "httpx_client_factory": _http_client,
                }
            ) as session:
                await session.initialize()
                if not ready.done():
                    ready.set_result(session)
                await asyncio.Event().wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            else:
                logger.warning("MCP session ended unexpectedly", exc_info=True)
        finally:
            if session is not None and self._session is session:
                self._session = None

    async def _connect(self) -> ClientSession:
        """Open a session, or raise McpUnavailableError."""
        ready: asyncio.Future[ClientSession] = self.loop.create_future()
        holder = asyncio.create_task(self._hold_session(ready))
        try:
            async with asyncio.timeout(CONNECT_TIMEOUT_SECONDS):
                session = await ready
        except Exception as exc:
            holder.cancel()
            self._retry_at = time.monotonic() + RETRY_DELAY_SECONDS
            logger.warning("cannot connect to the MCP server", exc_info=True)
            raise McpUnavailableError("The MCP server cannot be reached.") from exc
        self._holder = holder
        self._session = session
        return session

    async def _get_session(self) -> ClientSession:
        """Return the open session, connecting first if there is none.

        Concurrent callers share one connection attempt.
        """
        if self._session is not None:
            return self._session
        if self._connecting is None or self._connecting.done():
            if time.monotonic() < self._retry_at:
                raise McpUnavailableError("The MCP server was unreachable recently.")
            self._connecting = asyncio.create_task(self._connect())
            # Mark the error as retrieved in case every caller has been cancelled.
            self._connecting.add_done_callback(lambda t: t.cancelled() or t.exception())
        # Shield the attempt so that one cancelled request does not fail the others.
        return await asyncio.shield(self._connecting)

    def _discard(self, session: ClientSession) -> None:
        """Close a failed session, unless another caller has already replaced it."""
        if self._session is session:
            self._session = None
            if self._holder is not None:
                self._holder.cancel()

    # Methods that langchain-mcp-adapters calls on a session.

    async def list_tools(self, cursor: str | None = None) -> ListToolsResult:
        """Return one page of the tools the server publishes."""
        session = await self._get_session()
        return await session.list_tools(params=PaginatedRequestParams(cursor=cursor))

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None, **_: Any
    ) -> CallToolResult:
        """Call a tool, and retry once on a new session if the session has failed.

        The retry is safe because the campus tools only read data.
        """
        session = await self._get_session()
        try:
            return await session.call_tool(name, arguments)
        except Exception as exc:
            if not _is_session_failure(exc):
                raise
            self._discard(session)
        session = await self._get_session()
        return await session.call_tool(name, arguments)

    # Tool list.

    async def _refresh_tools(self) -> None:
        """Load the tool list and restart its lifetime."""
        # A failed refresh is retried after a short delay, and the old list is kept.
        self._tools_expire_at = time.monotonic() + RETRY_DELAY_SECONDS
        async with asyncio.timeout(2 * CONNECT_TIMEOUT_SECONDS):
            self._tools = await load_mcp_tools(cast(ClientSession, self))
        self._tools_expire_at = time.monotonic() + TOOLS_TTL_SECONDS

    async def tools(self) -> list[BaseTool]:
        """Return the published tools, or an empty list if they cannot be loaded.

        Only the first call waits for the server. Later calls return the known
        tools immediately and refresh an old list in the background.
        """
        expired = time.monotonic() >= self._tools_expire_at
        idle = self._refreshing is None or self._refreshing.done()
        if idle and (expired or not self._tools):
            self._refreshing = asyncio.create_task(self._refresh_tools())
            self._refreshing.add_done_callback(lambda t: t.cancelled() or t.exception())
        if not self._tools and self._refreshing is not None:
            try:
                await asyncio.shield(self._refreshing)
            except Exception as exc:  # noqa: BLE001 - continue without campus tools
                logger.warning("campus tools are unavailable (%s)", type(exc).__name__)
        return self._tools

    def status(self) -> dict[str, Any]:
        """Describe the connection for the health endpoint."""
        return {
            "configured": True,
            "connected": self._session is not None,
            "count": len(self._tools),
        }

    async def close(self) -> None:
        """Close the session and stop the background work."""
        tasks = [
            task
            for task in (self._refreshing, self._connecting, self._holder)
            if task is not None and not task.done()
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._session = None


_connection: McpConnection | None = None


def get_connection() -> McpConnection | None:
    """Return the shared connection, or None if no MCP server is configured."""
    global _connection
    url = get_settings().mcp_server_url.strip()
    if not url:
        return None
    # A connection belongs to one event loop.
    # Tests and evaluations may use a new loop for each test.
    current = _connection
    if (
        current is None
        or current.url != url
        or current.loop is not asyncio.get_running_loop()
    ):
        current = _connection = McpConnection(url)
    return current


def connection_status() -> dict[str, Any]:
    """Describe the campus tool connection for the health endpoint."""
    connection = get_connection()
    if connection is None:
        return {"configured": False, "connected": False, "count": 0}
    return connection.status()


async def close_connection() -> None:
    """Close the shared connection."""
    global _connection
    connection, _connection = _connection, None
    if connection is not None:
        await connection.close()
