"""Reuse recent results of the campus tools.

Campus data is the same for every user, so a result can serve several requests.
An older copy also stands in for a service that is temporarily unavailable, when
the data changes slowly enough for the copy to be useful.
"""

import json
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from .maps.inference import SHOW_MAP_TOOL_NAME
from .mcp_tools import tool_group


@dataclass(frozen=True)
class _Lifetime:
    """How long a result is used, in seconds."""

    # A result of at most this age replaces a request.
    fresh: float
    # A result of at most this age is used when a request fails.
    fallback: float


_MINUTE, _HOUR, _DAY = 60.0, 3_600.0, 86_400.0
_LIFETIMES = {
    # Arrival predictions are wrong within a minute or two.
    "bus": _Lifetime(fresh=15.0, fallback=0.0),
    # Results say whether a location is open now.
    "eats": _Lifetime(fresh=_MINUTE, fallback=30 * _MINUTE),
    "courses": _Lifetime(fresh=_HOUR, fallback=7 * _DAY),
    "maps": _Lifetime(fresh=_DAY, fallback=7 * _DAY),
}

_MAX_RESULTS = 500
_CAMPUS_TIME_ZONE = ZoneInfo("America/New_York")

# Results with the time they were stored, oldest first.
_results: dict[str, tuple[float, str]] = {}


def _key(name: str, arguments: dict[str, Any]) -> str:
    return f"{name} {json.dumps(arguments, sort_keys=True, default=str)}"


def _lifetime(name: str) -> _Lifetime | None:
    """Return the lifetime of a tool's results, or None if they are not kept."""
    if name == SHOW_MAP_TOOL_NAME:
        return None
    return _LIFETIMES.get(tool_group(name) or "")


def store(name: str, arguments: dict[str, Any], result: str) -> None:
    """Keep a successful result."""
    if _lifetime(name) is None:
        return
    key = _key(name, arguments)
    _results.pop(key, None)
    _results[key] = (time.time(), result)
    while len(_results) > _MAX_RESULTS:
        del _results[next(iter(_results))]


def fresh(name: str, arguments: dict[str, Any]) -> str | None:
    """Return a result that is recent enough to use instead of a request."""
    lifetime, saved = _lifetime(name), _results.get(_key(name, arguments))
    if lifetime is None or saved is None or time.time() - saved[0] > lifetime.fresh:
        return None
    return saved[1]


def fallback(name: str, arguments: dict[str, Any]) -> str | None:
    """Return an older result to use after a failure, with a note about its age."""
    lifetime, saved = _lifetime(name), _results.get(_key(name, arguments))
    if lifetime is None or saved is None or time.time() - saved[0] > lifetime.fallback:
        return None
    saved_at = datetime.fromtimestamp(saved[0], _CAMPUS_TIME_ZONE)
    return (
        "[The live lookup failed. This is a saved result from "
        f"{saved_at:%a, %b %-d, %-I:%M %p}. Tell the user that it may be out of "
        f"date.]\n{saved[1]}"
    )


def clear() -> None:
    """Forget all results."""
    _results.clear()
