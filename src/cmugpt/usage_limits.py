"""Daily spending limit for each user.

Every model request reports its cost, and the limit applies to the total of a
user's day. Cost is a fairer measure than tokens, because cached input and small
models cost a fraction of the price of other tokens.

Usage is stored in PostgreSQL next to user memory, so it survives deployments
and is shared between worker processes. Without a database, usage is kept in
process memory.

The limit is checked before each request. A request that exceeds the limit
still completes, and later requests are rejected. If the database cannot be
reached, requests are allowed, so that a failure here does not stop the service.

`user_id` comes from the request body, so the limit relies on the Surface to
authenticate users and on AGENT_SHARED_SECRET to restrict direct callers.
"""

import logging
from datetime import date, datetime
from zoneinfo import ZoneInfo

from .memory.store import database_pool
from .settings import get_settings

logger = logging.getLogger(__name__)

# Requests without a user_id share one counter. The Surface always sends a user_id.
_ANONYMOUS_KEY = "anonymous"

# Maximum time to wait for a database connection, in seconds.
_POOL_TIMEOUT_SECONDS = 2.0

# The limit resets at midnight for the people who use the service.
_CAMPUS_TIME_ZONE = ZoneInfo("America/New_York")

# Usage in US dollars by (day, user) when no database is configured.
_local_usage: dict[tuple[date, str], float] = {}


class DailyLimitError(Exception):
    """Raised when a user has reached the daily limit."""

    def __init__(self) -> None:
        super().__init__("You have reached today's usage limit. It resets at midnight.")


def _today() -> date:
    """Return the current date in Pittsburgh."""
    return datetime.now(_CAMPUS_TIME_ZONE).date()


async def spent_today(user_id: str | None) -> float:
    """Return what the user's requests have cost today, in US dollars."""
    key = (_today(), user_id or _ANONYMOUS_KEY)
    pool = database_pool()
    if pool is None:
        return _local_usage.get(key, 0.0)
    async with pool.connection(timeout=_POOL_TIMEOUT_SECONDS) as conn:
        cursor = await conn.execute(
            "SELECT cost_usd FROM agent_memory.daily_usage "
            "WHERE day = %s AND user_id = %s",
            key,
        )
        row = await cursor.fetchone()
    return float(row["cost_usd"]) if row else 0.0


async def ensure_within_daily_limit(user_id: str | None) -> None:
    """Raise DailyLimitError if the user has reached today's limit."""
    try:
        spent = await spent_today(user_id)
    except Exception:
        logger.warning("usage limit check failed, allowing", exc_info=True)
        return
    if spent >= get_settings().daily_cost_limit_usd:
        raise DailyLimitError


async def record_cost(user_id: str | None, cost_usd: float) -> None:
    """Add a cost to the user's total for today and delete earlier days.

    Log a failure instead of raising it, because the answer is already complete.
    """
    if cost_usd <= 0:
        return
    today = _today()
    key = user_id or _ANONYMOUS_KEY
    pool = database_pool()
    if pool is None:
        for day, user in [entry for entry in _local_usage if entry[0] < today]:
            del _local_usage[day, user]
        _local_usage[today, key] = _local_usage.get((today, key), 0.0) + cost_usd
        return
    try:
        async with pool.connection(timeout=_POOL_TIMEOUT_SECONDS) as conn:
            await conn.execute(
                "INSERT INTO agent_memory.daily_usage AS usage "
                "(day, user_id, cost_usd) VALUES (%s, %s, %s) "
                "ON CONFLICT (day, user_id) "
                "DO UPDATE SET cost_usd = usage.cost_usd + excluded.cost_usd",
                (today, key, cost_usd),
            )
            await conn.execute(
                "DELETE FROM agent_memory.daily_usage WHERE day < %s", (today,)
            )
    except Exception:
        logger.warning("usage could not be recorded", exc_info=True)
