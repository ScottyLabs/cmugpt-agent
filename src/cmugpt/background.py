"""Run work that should finish after the response has been sent."""

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

logger = logging.getLogger(__name__)

# Keep strong references to the tasks until they complete.
# The event loop holds only weak references, so a task could otherwise be dropped.
_TASKS: set[asyncio.Task[Any]] = set()


async def _run(name: str, work: Coroutine[Any, Any, Any]) -> None:
    """Run the work and log a failure, since no caller receives it."""
    try:
        await work
    except Exception:
        logger.warning("background task %s failed", name, exc_info=True)


def spawn(name: str, work: Coroutine[Any, Any, Any]) -> None:
    """Start the work in a background task. `name` identifies it in the logs."""
    task = asyncio.create_task(_run(name, work))
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)


async def drain(timeout: float = 15.0) -> None:
    """Wait for the background tasks before the database pool closes.

    Cancel tasks that are still running after `timeout` seconds. This keeps a
    stalled model request from blocking shutdown.
    """
    tasks = list(_TASKS)
    if not tasks:
        return
    _, pending = await asyncio.wait(tasks, timeout=timeout)
    if pending:
        logger.warning("cancelling %d background task(s) at shutdown", len(pending))
        for task in pending:
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
