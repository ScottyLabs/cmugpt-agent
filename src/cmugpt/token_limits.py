"""Per-user daily token budget.

Usage is stored in SQLite, so the budget survives restarts and is shared
between worker processes.

The limit is checked before each request. A request that exceeds the limit
still completes, and later requests are rejected.

`user_id` comes from the request body, so the budget relies on the Surface to
authenticate users and on AGENT_SHARED_SECRET to restrict direct callers.
"""

import sqlite3
from datetime import UTC, datetime

from .settings import get_settings

# Maximum number of tokens, input and output, per user per UTC day.
DAILY_TOKEN_LIMIT = 1_000_000

# Requests without a user_id share one counter. The Surface always sends a user_id.
_ANONYMOUS_KEY = "anonymous"


_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS daily_usage ("
    "  day TEXT NOT NULL,"
    "  user_id TEXT NOT NULL,"
    "  tokens INTEGER NOT NULL DEFAULT 0,"
    "  PRIMARY KEY (day, user_id)"
    ")"
)


class DailyTokenLimitError(Exception):
    """Raised when a user has exhausted the daily token budget."""

    def __init__(self, user_id: str, used: int) -> None:
        self.user_id = user_id
        self.used = used
        super().__init__(
            f"Daily token limit reached ({used}/{DAILY_TOKEN_LIMIT}). "
            "Please try again tomorrow."
        )


def _db_path() -> str:
    """Return the path of the usage database."""
    # The default file is lost on redeploy, which resets usage.
    # Losing it undercounts usage and does not block users.
    return get_settings().token_usage_db


def _today() -> str:
    """Return the current UTC date as a string."""
    # Use UTC so every worker agrees on the day boundary.
    return datetime.now(UTC).strftime("%Y-%m-%d")


def _connect() -> sqlite3.Connection:
    """Open the usage database, creating the table if needed."""
    conn = sqlite3.connect(_db_path(), timeout=5)
    conn.execute(_SCHEMA)
    return conn


def _user_key(user_id: str | None) -> str:
    """Return the counter key for a user, or the shared anonymous key."""
    return user_id or _ANONYMOUS_KEY


def _read_tokens(key: str) -> int:
    """Return today's token count for the key."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT tokens FROM daily_usage WHERE day = ? AND user_id = ?",
            (_today(), key),
        ).fetchone()
    return int(row[0]) if row else 0


def ensure_within_daily_limit(user_id: str | None) -> None:
    """Raise DailyTokenLimitError if the user has exhausted today's budget."""
    key = _user_key(user_id)
    used = _read_tokens(key)
    if used >= DAILY_TOKEN_LIMIT:
        raise DailyTokenLimitError(key, used)


def record_usage(user_id: str | None, tokens: int) -> None:
    """Add `tokens` to the user's count for today and delete earlier days."""
    if tokens <= 0:
        return
    today = _today()
    # Add to today's count, then delete the rows for earlier days.
    with _connect() as conn:
        conn.execute(
            "INSERT INTO daily_usage (day, user_id, tokens) VALUES (?, ?, ?) "
            "ON CONFLICT (day, user_id) DO UPDATE SET tokens = tokens + ?",
            (today, _user_key(user_id), tokens, tokens),
        )
        conn.execute("DELETE FROM daily_usage WHERE day < ?", (today,))
