"""Validate map requests and build map payloads without a model.

The model requests a map by calling maps_show_map (maps/tool.py). This module
validates the requested building codes against the catalog and builds the
payload. A response has a map only when the model requests one.
"""

import re
from typing import Any
from urllib.parse import quote

from ..schema import CmuMaps
from ..settings import get_settings
from .buildings import LOCATION_ID_TO_LABEL

# Name of the local tool the model calls to attach a map.
# The maps_ prefix places it in the maps tool group.
SHOW_MAP_TOOL_NAME = "maps_show_map"

# Match building codes such as GHC.
# The code table comes from maps/buildings.py.
LOCATION_ID_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,4}\b")


def _location_from_id(loc_id: str | None) -> tuple[str, str | None] | None:
    """Return (code, label) for a well-formed building code, or None."""
    if not isinstance(loc_id, str):
        return None
    normalized = loc_id.strip().upper()
    if not normalized:
        return None
    match = LOCATION_ID_RE.fullmatch(normalized)
    if not match:
        return None
    return normalized, LOCATION_ID_TO_LABEL.get(normalized)


def _base_url() -> str:
    """Return the configured CMU Maps address without a trailing slash."""
    return get_settings().cmu_maps_url.rstrip("/")


def _location_url(target: str) -> str:
    """Return the CMU Maps URL for one building."""
    encoded = quote(target, safe="")
    return f"{_base_url()}/{encoded}?dst={encoded}"


def _directions_url(src: str, dest: str) -> str:
    """Return the CMU Maps URL for a route between two buildings."""
    encoded_target = quote(dest, safe="")
    encoded_src = quote(src, safe="")
    encoded_dest = quote(dest, safe="")
    return f"{_base_url()}/{encoded_target}?src={encoded_src}&dst={encoded_dest}"


def _maps_payload_for_location(
    target: tuple[str, str | None],
) -> CmuMaps:
    """Build the map payload for one building."""
    loc_id, label = target
    return CmuMaps(
        url=_location_url(loc_id),
        mode="location",
        target=loc_id,
        target_label=label,
        src=None,
        src_label=None,
        dest=loc_id,
        dest_label=label,
    )


def _maps_payload_for_directions(
    src: tuple[str, str | None],
    dest: tuple[str, str | None],
) -> CmuMaps:
    """Build the map payload for a route."""
    src_id, src_label = src
    dest_id, dest_label = dest
    return CmuMaps(
        url=_directions_url(src_id, dest_id),
        mode="directions",
        target=dest_id,
        target_label=dest_label,
        src=src_id,
        src_label=src_label,
        dest=dest_id,
        dest_label=dest_label,
    )


def _tool_arguments(call: dict[str, Any]) -> dict[str, Any]:
    """Return the arguments of a recorded tool call."""
    arguments = call.get("arguments")
    return arguments if isinstance(arguments, dict) else {}


def _catalog_location(loc_id: Any) -> tuple[str, str | None] | None:
    """Return (code, label) if the catalog contains the code, or None."""
    loc = _location_from_id(loc_id) if isinstance(loc_id, str) else None
    return loc if loc and loc[0] in LOCATION_ID_TO_LABEL else None


def _maps_from_show_map(call: dict[str, Any]) -> CmuMaps | None:
    """Return the map payload for a valid maps_show_map call, or None.

    The arguments are recorded before the tool schema validates them, so the
    building codes are checked against the catalog. A call with an unknown
    destination is ignored, and an unknown origin is dropped.
    """
    if call.get("name") != SHOW_MAP_TOOL_NAME:
        return None
    args = _tool_arguments(call)
    dest = _catalog_location(args.get("destination"))
    if not dest:
        return None
    # Build a route when a valid origin differs from the destination.
    src = _catalog_location(args.get("origin"))
    if src and src[0] != dest[0]:
        return _maps_payload_for_directions(src, dest)
    return _maps_payload_for_location(dest)


def requested_map(tool_invocations: list[dict[str, Any]]) -> CmuMaps:
    """Return the map that the model requested for this turn, or an empty payload.

    The most recent valid call of maps_show_map is used. A turn without such a call
    has no map.
    """
    # The query text is not searched for a building.
    # Pattern matching alone would, for example, treat "hi" as a building code.
    for call in reversed(tool_invocations):
        requested = _maps_from_show_map(call)
        if requested:
            return requested
    return CmuMaps()
