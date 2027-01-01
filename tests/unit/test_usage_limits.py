"""Unit tests for the daily usage limit.

With DATABASE_URL set, as in CI, the tests use PostgreSQL. Otherwise, they use
the in-memory counters.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any

import pytest

from cmugpt import memory, usage_limits
from cmugpt.settings import get_settings
from cmugpt.usage_limits import DailyLimitError


@pytest.fixture
async def user() -> AsyncIterator[str]:
    """Open the store and return a user ID without recorded usage."""
    await memory.setup_store()
    yield f"budget-{uuid.uuid4().hex}"
    await memory.close_store()


async def test_usage_adds_up_and_reaches_the_limit(user: str) -> None:
    assert await usage_limits.spent_today(user) == 0
    await usage_limits.record_cost(user, 0.01)
    await usage_limits.record_cost(user, 0)
    await usage_limits.record_cost(user, 0.02)
    assert await usage_limits.spent_today(user) == pytest.approx(0.03)
    await usage_limits.ensure_within_daily_limit(user)

    await usage_limits.record_cost(user, get_settings().daily_cost_limit_usd)
    with pytest.raises(DailyLimitError):
        await usage_limits.ensure_within_daily_limit(user)


async def test_usage_resets_each_day(
    user: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    today = usage_limits._today()
    await usage_limits.record_cost(user, get_settings().daily_cost_limit_usd)
    monkeypatch.setattr(usage_limits, "_today", lambda: today + timedelta(days=1))
    await usage_limits.ensure_within_daily_limit(user)


async def test_database_failure_allows_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BrokenPool:
        def connection(self, timeout: float) -> Any:
            raise OSError("database is down")

    monkeypatch.setattr(usage_limits, "database_pool", BrokenPool)
    await usage_limits.ensure_within_daily_limit("u1")
    await usage_limits.record_cost("u1", 0.01)
