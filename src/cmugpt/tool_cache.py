"""Cache the results of the campus tools.

Campus data is the same for every user, so one result can serve several requests.
When a lookup fails, use a stale cached result only within the tool's fallback
window.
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
    """Maximum ages of a cached result, in seconds."""

    # Maximum age for serving a cached result without making a new request.
    fresh: float
    # Maximum age for serving a stale result after a failed lookup.
    fallback: float


_MINUTE, _HOUR, _DAY = 60.0, 3_600.0, 86_400.0
_LIFETIMES = {
    # Bus arrival predictions become stale quickly.
    "bus": _Lifetime(fresh=15.0, fallback=0.0),
    # Dining results include whether a location is currently open.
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
    """Return the lifetime of a tool's results, or None if they are not cached."""
    if name == SHOW_MAP_TOOL_NAME:
        return None
    return _LIFETIMES.get(tool_group(name) or "")


def store(name: str, arguments: dict[str, Any], result: str) -> None:
    """Cache a successful result."""
    if _lifetime(name) is None:
        return
    key = _key(name, arguments)
    _results.pop(key, None)
    _results[key] = (time.time(), result)
    while len(_results) > _MAX_RESULTS:
        del _results[next(iter(_results))]


def fresh(name: str, arguments: dict[str, Any]) -> str | None:
    """Return a fresh cached result, if available."""
    lifetime, saved = _lifetime(name), _results.get(_key(name, arguments))
    if lifetime is None or saved is None or time.time() - saved[0] > lifetime.fresh:
        return None
    return saved[1]


def fallback(name: str, arguments: dict[str, Any]) -> str | None:
    """Return a stale result within the fallback window, with a note about its age."""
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
    """Clear the tool result cache."""
    _results.clear()
