"""Validate map requests and build CMU Maps payloads without a model.

The model requests a map by calling maps_show_map (maps/tool.py). This module
validates the requested building codes against the catalog and builds the map
URL. It can also infer a map from the query text with pattern matching, for
callers that do not bind the map tool. The graph binds the tool whenever maps
are enabled, so it uses only the model's request.

The module also repairs answers that claim a lookup failed when a map is
attached.
"""

import re
from typing import Any
from urllib.parse import quote

from ..guards import latest_user_text
from ..schema import AgentResponse, CmuMaps
from .buildings import (
    KNOWN_CMU_LOCATIONS,
    LOCATION_ID_TO_LABEL,
    normalize,
)

CMU_MAPS_BASE_URL = "https://maps.scottylabs.org"

# Name of the local tool the model calls to attach a map.
# The maps_ prefix places it in the maps tool group.
SHOW_MAP_TOOL_NAME = "maps_show_map"

CMU_MAPS_QUERY_RE = re.compile(
    r"\b("
    # "where'?s?" also matches "wheres" without an apostrophe.
    r"where'?s?|located|location|directions?|route|path|map|walk|walking|"
    r"get\s+to|go\s+to|take\s+me|show\s+me|navigate|how\s+far|from|between"
    r")\b",
    re.IGNORECASE,
)

# Match building codes such as GHC.
# The alias and code tables come from maps/buildings.py.
LOCATION_ID_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,4}\b")
PAREN_LOCATION_RE = re.compile(
    r"(?P<label>[A-Z][A-Za-z0-9 '&.-]{1,80})\s*\((?P<id>[A-Z0-9]{2,5})\)"
)

# Patterns for claims that a lookup or routing tool failed.
# The model may report a routing failure even when a valid map is attached.
# Such claims are removed from the answer.
_MAP_FAILURE_VERBS = (
    r"wasn['\u2019]?t\s+able|was\s+not\s+able|not\s+able|"
    r"couldn['\u2019]?t|could\s+not|cannot|can['\u2019]?t|"
    r"unable|unavailable|failed|fail|error|issue|problem|trouble|"
    r"didn['\u2019]?t\s+(?:find|return|work|give|provide)|"
    r"did\s+not\s+(?:find|return|work|give|provide)|"
    r"isn['\u2019]?t\s+(?:working|available|responding)|"
    r"(?:is\s+)?not\s+(?:working|available|responding)|"
    r"return(?:ed|ing)?\s+no"
)

_MAP_FAILURE_OBJECTS = (
    r"look(?:ing|ed)?\s*up|retriev\w*|find(?:ing)?|locat(?:e|ing|ions?)|"
    r"data|directions?|route|routing|path|building|tool"
)

# Match failure claims about routing tools, not ordinary directions.
# For example, "the route tool is not working" is a failure claim.
# "Head toward the building, you can't miss it" is not.
_MAP_FAILURE_SUBJECT = (
    r"(?:rout(?:e|ing)|path|direction)\w*\s+"
    r"(?:tool|lookup|api|service|request|call|data)"
)

MAP_FAILURE_CLAIM_RE = re.compile(
    rf"\b(?:(?:{_MAP_FAILURE_VERBS})\b.{{0,200}}?\b(?:{_MAP_FAILURE_OBJECTS})"
    rf"|(?:{_MAP_FAILURE_SUBJECT})\b.{{0,60}}?\b(?:{_MAP_FAILURE_VERBS}))\b",
    re.IGNORECASE | re.DOTALL,
)

# Match sentences that send the user to an external map or website.
# They are removed when a map is attached.
EXTERNAL_MAP_REDIRECT_RE = re.compile(
    r"\b(official\s+cmu\s+website|cmu\.edu|google\s+maps?)\b",
    re.IGNORECASE,
)


def _clean_location_phrase(text: str) -> str:
    """Strip trailing punctuation and "on the CMU campus" from a location phrase."""
    cleaned = re.sub(r"[?!.,;:]+$", "", text.strip())
    cleaned = re.sub(
        r"\b(on|at|in)\s+(?:the\s+)?(?:cmu|carnegie mellon)\s+campus\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", cleaned).strip(" \"'")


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


def _location_from_text(text: str | None) -> tuple[str, str | None] | None:
    """Find a known building in free text and return (code, label), or None."""
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = _clean_location_phrase(text)
    lowered = normalize(cleaned)

    for alias, loc_id, label in KNOWN_CMU_LOCATIONS:
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            return loc_id, label

    # Treat an uppercase token as a building code only if the catalog contains it.
    # Other capitalized words must not produce a map.
    explicit_id = LOCATION_ID_RE.search(cleaned)
    if explicit_id:
        loc = _location_from_id(explicit_id.group(0))
        if loc and loc[0] in LOCATION_ID_TO_LABEL:
            return loc
    return None


def _location_from_tool_result(result: str | None) -> tuple[str, str | None] | None:
    """Find a building in a tool result, preferring the "Name (CODE)" form."""
    if not isinstance(result, str):
        return None
    for match in PAREN_LOCATION_RE.finditer(result):
        loc = _location_from_id(match.group("id"))
        if loc:
            return loc[0], match.group("label").strip()
    return _location_from_text(result)


def _direction_locations_from_query(
    query: str,
) -> tuple[tuple[str, str | None], tuple[str, str | None]] | None:
    """Return the (origin, destination) of a route request, or None."""
    # Route phrasings, such as "from X to Y" and "between X and Y".
    patterns = [
        re.compile(
            r"\bfrom\s+(?P<src>.+?)\s+to\s+(?P<dest>.+?)(?:[?!.,;:]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bto\s+(?P<dest>.+?)\s+from\s+(?P<src>.+?)(?:[?!.,;:]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bbetween\s+(?P<src>.+?)\s+and\s+(?P<dest>.+?)(?:[?!.,;:]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"^\s*(?P<dest>[A-Za-z0-9 '&.-]+?)\s+from\s+"
            r"(?P<src>[A-Za-z0-9 '&.-]+?)(?:[?!.,;:]|$)",
            re.IGNORECASE,
        ),
        # Match an origin given as the speaker's position.
        # For example, "I'm at Gates, how do I get to Baker".
        # The origin stops at punctuation so that it excludes the question.
        re.compile(
            r"\b(?:i'?m|i\s+am|we'?re|we\s+are)\s+(?:at|in|near|by)\s+"
            r"(?P<src>[^,.;?!]+?)[,.;]?\s.*?"
            r"\b(?:get|go|walk|head|come)\s+(?:over\s+)?to\s+"
            r"(?P<dest>.+?)(?:[?!.,;:]|$)",
            re.IGNORECASE,
        ),
    ]
    for pattern in patterns:
        match = pattern.search(query)
        if not match:
            continue
        src = _location_from_text(match.group("src"))
        dest = _location_from_text(match.group("dest"))
        if src and dest:
            return src, dest
    return None


# Match a trailing room number, as in "Wean 5310".
# The map shows the building, since indoor data requires authentication.
_ROOM_SUFFIX_RE = re.compile(r"\s+[A-Za-z]?\d{2,4}[A-Za-z]?$")
_FILLER_RE = re.compile(
    r"^(?:please|hey|hi|ok(?:ay)?)[\s,]+|[\s,]+(?:please|thanks|thank\s+you)$",
    re.IGNORECASE,
)


def _bare_location_query(query: str) -> tuple[str, str | None] | None:
    """Resolve a message that consists only of a location, such as "newell simon hall".

    The whole message, without filler words or a room number, must match one
    alias exactly. A location inside a longer sentence needs an explicit
    location phrase such as "where is".
    """
    cleaned = _FILLER_RE.sub("", _clean_location_phrase(query))
    cleaned = _ROOM_SUFFIX_RE.sub("", cleaned).strip()
    if not cleaned or len(cleaned) < 2:
        return None
    lowered = normalize(cleaned)
    for alias, loc_id, label in KNOWN_CMU_LOCATIONS:
        if lowered == alias:
            return loc_id, label
    return _location_from_id(cleaned)


def _target_location_from_query(query: str) -> tuple[str, str | None] | None:
    """Return the location a query asks about, or None."""
    # Location phrasings, such as "where is X" and "directions to X".
    patterns = [
        re.compile(
            r"\bwhere\s+is\s+(?P<target>.+?)(?:[?!.,;:]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bwhere(?:'s|s)\s+(?P<target>.+?)(?:[?!.,;:]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:show|find|locate)\s+(?:me\s+)?(?P<target>.+?)(?:[?!.,;:]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:directions?|route|path|walk|walking|get\s+to|go\s+to)\s+"
            r"(?:to\s+)?(?P<target>.+?)(?:[?!.,;:]|$)",
            re.IGNORECASE,
        ),
    ]
    for pattern in patterns:
        match = pattern.search(query)
        if not match:
            continue
        target = _location_from_text(match.group("target"))
        if target:
            return target
    return _location_from_text(query)


def _location_url(target: str) -> str:
    """Return the CMU Maps URL for one building."""
    encoded = quote(target, safe="")
    return f"{CMU_MAPS_BASE_URL}/{encoded}?dst={encoded}"


def _directions_url(src: str, dest: str) -> str:
    """Return the CMU Maps URL for a route between two buildings."""
    encoded_target = quote(dest, safe="")
    encoded_src = quote(src, safe="")
    encoded_dest = quote(dest, safe="")
    return f"{CMU_MAPS_BASE_URL}/{encoded_target}?src={encoded_src}&dst={encoded_dest}"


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


def _is_valid_cmu_maps_url(url: str | None) -> bool:
    """Return whether the URL points to CMU Maps."""
    return isinstance(url, str) and url.startswith(f"{CMU_MAPS_BASE_URL}/")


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


def _infer_cmu_maps(
    messages: list[dict[str, Any]],
    tool_invocations: list[dict[str, Any]],
    *,
    model_decides: bool = False,
) -> CmuMaps:
    """Return the map for this turn, or an empty payload.

    A valid maps_show_map call takes priority, and the most recent one is used.
    When `model_decides` is set, the absence of such a call means no map.
    Otherwise the map is inferred from routing tool arguments, the query text,
    and building lookup results, in that order.
    """
    # Use the model's most recent maps_show_map call when one is valid.
    for call in reversed(tool_invocations):
        decided = _maps_from_show_map(call)
        if decided:
            return decided

    # If the map tool was bound and the model did not call it, attach no map.
    # Pattern matching alone would, for example, treat "hi" as a building code.
    if model_decides:
        return CmuMaps()

    query = latest_user_text(messages)
    if not query:
        return CmuMaps()
    # Without a location phrase, accept only a message that is a bare location.
    if not CMU_MAPS_QUERY_RE.search(query):
        bare = _bare_location_query(query)
        return _maps_payload_for_location(bare) if bare else CmuMaps()

    # Resolve the map from the remaining sources in priority order.
    # Route from routing tool arguments.
    for call in tool_invocations:
        name = call.get("name")
        args = _tool_arguments(call)
        if name in {"maps_get_path", "maps_distance_between"}:
            src = _location_from_id(args.get("start_id"))
            dest = _location_from_id(args.get("end_id"))
            if src and dest:
                return _maps_payload_for_directions(src, dest)

    # Route from the query text.
    query_direction = _direction_locations_from_query(query)
    if query_direction:
        src, dest = query_direction
        return _maps_payload_for_directions(src, dest)

    # Building from lookup tool results.
    for call in tool_invocations:
        name = call.get("name")
        if name not in {"maps_search_buildings", "maps_list_possible_locations"}:
            continue
        args = _tool_arguments(call)
        target = _location_from_tool_result(call.get("result")) or _location_from_text(
            args.get("query")
        )
        if target:
            return _maps_payload_for_location(target)

    # Location from the query text.
    target = _target_location_from_query(query)
    if target:
        return _maps_payload_for_location(target)
    return CmuMaps()


def query_has_map_intent(query: str) -> bool:
    """Return whether the query alone identifies a building or route.

    The graph buffers answers to such queries so that a false failure claim can
    be removed before any text is streamed.
    """
    if not query:
        return False
    if not CMU_MAPS_QUERY_RE.search(query):
        return _bare_location_query(query) is not None
    if _direction_locations_from_query(query):
        return True
    return _target_location_from_query(query) is not None


def _cmu_maps_success_text(cmu_maps: CmuMaps) -> str:
    """Return a short sentence that points the user to the attached map.

    The sentence replaces an answer that wrongly claims a lookup failed.
    """
    if cmu_maps.mode == "directions":
        src = cmu_maps.src_label or cmu_maps.src or "your starting point"
        dest = cmu_maps.dest_label or cmu_maps.dest or "your destination"
        src_id = f" ({cmu_maps.src})" if cmu_maps.src else ""
        dest_id = f" ({cmu_maps.dest})" if cmu_maps.dest else ""
        return (
            f"Here's the suggested route from **{src}{src_id}** to "
            f"**{dest}{dest_id}** on the Carnegie Mellon University campus. "
            "Follow the highlighted path on the map below."
        )

    target = cmu_maps.target_label or cmu_maps.target or "that location"
    return f"Here's **{target}** on CMU Maps."


# Split a line into sentences.
# Lines are processed one at a time so Markdown headings and list items stay separate.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Match a leading list marker or heading.
# The prefix is kept when the first sentence of a line is removed.
_LINE_PREFIX_RE = re.compile(r"^\s*(?:[-*+]\s+|#{1,6}\s+|\d+[.)]\s+)?")


def _is_failure_sentence(sentence: str) -> bool:
    """Return whether the sentence claims a failure or points to an external map."""
    return bool(
        MAP_FAILURE_CLAIM_RE.search(sentence)
        or EXTERNAL_MAP_REDIRECT_RE.search(sentence)
    )


def _scrub_line(line: str) -> str:
    """Remove failure claims from a line while keeping its other sentences.

    Return an empty string when every sentence is removed.
    """
    stripped = line.strip()
    if not stripped:
        return line
    # Set the list marker aside before splitting.
    # A marker such as "1. " would be split off as its own sentence.
    prefix_match = _LINE_PREFIX_RE.match(stripped)
    prefix = prefix_match.group(0) if prefix_match else ""
    sentences = _SENTENCE_SPLIT_RE.split(stripped[len(prefix) :])
    kept = [s for s in sentences if not _is_failure_sentence(s)]
    if len(kept) == len(sentences):
        return line
    if not kept:
        return ""
    return prefix + " ".join(kept)


def _strip_false_map_failure(text: str) -> str:
    """Remove sentences that claim a lookup failed or point to an external map.

    Other sentences, such as directions, are kept.
    """
    kept: list[str] = []
    for line in text.splitlines():
        scrubbed = _scrub_line(line)
        # Drop lines that become empty.
        # Keep the original blank lines between paragraphs.
        if scrubbed.strip() or not line.strip():
            kept.append(scrubbed)
    cleaned = "\n".join(kept)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


_LOW_VALUE_REMAINDER_RE = re.compile(
    r"^\s*(?:let me know|feel free|hope (?:this|that) helps|"
    r"is there anything else|happy to help|anything else)",
    re.IGNORECASE,
)


def _is_low_value_remainder(text: str) -> bool:
    """Return whether the remaining text is empty or only a closing pleasantry."""
    return len(text.strip()) < 15 or bool(_LOW_VALUE_REMAINDER_RE.match(text))


def _repair_false_map_failure(text: str, cmu_maps: CmuMaps) -> str:
    """Replace a false failure claim with a sentence that points to the map.

    Any useful text that remains, such as directions, is kept after it.
    """
    success = _cmu_maps_success_text(cmu_maps)
    scrubbed = _strip_false_map_failure(text)
    if scrubbed and not _is_low_value_remainder(scrubbed):
        return f"{success}\n\n{scrubbed}"
    return success


def _apply_cmu_maps_guard(
    parsed: AgentResponse,
    messages: list[dict[str, Any]],
    tool_invocations: list[dict[str, Any]],
    *,
    model_decides: bool = False,
) -> AgentResponse:
    """Attach the validated map to the response and repair contradictory text.

    If no map applies, an invalid map URL on the response is cleared.
    """
    inferred = _infer_cmu_maps(messages, tool_invocations, model_decides=model_decides)
    if inferred.url:
        parsed.cmu_maps = inferred
        # Rewrite text that claims the lookup failed while a map is attached.
        if MAP_FAILURE_CLAIM_RE.search(parsed.response_text or ""):
            parsed.response_text = _repair_false_map_failure(
                parsed.response_text or "", inferred
            )
    elif not _is_valid_cmu_maps_url(parsed.cmu_maps.url):
        parsed.cmu_maps = CmuMaps()
    return parsed
