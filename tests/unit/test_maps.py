"""Unit tests for map selection and map intent in cmugpt.maps.inference.

The tests need no model, MCP server, or network. The map tests check that a
response gets a map only from a valid maps_show_map call. The intent tests
check which queries the graph buffers, and that a building mentioned in passing
does not count as map intent.
"""

from typing import Any

from cmugpt.maps.inference import _requested_cmu_maps, query_has_map_intent


def _summary(tool_invocations: list[dict[str, Any]]) -> str:
    """Summarize the requested map as `none`, `@CODE`, or `SRC->DEST`."""
    maps = _requested_cmu_maps(tool_invocations)
    if not maps.url:
        return "none"
    if maps.mode == "directions":
        return f"{maps.src}->{maps.dest}"
    return f"@{maps.target}"


def assert_map(tool_invocations: list[dict[str, Any]], expected: str) -> None:
    """Assert that the tool calls produce the expected map summary."""
    actual = _summary(tool_invocations)
    if actual != expected:
        raise AssertionError(f"{tool_invocations!r}: expected {expected}, got {actual}")


def _show_map_call(destination: Any, origin: Any = None) -> dict[str, Any]:
    """Build a recorded maps_show_map call."""
    args: dict[str, Any] = {"destination": destination}
    if origin is not None:
        args["origin"] = origin
    return {"name": "maps_show_map", "arguments": args, "result": "Map attached."}


def test_no_show_map_call_means_no_map() -> None:
    assert_map([], "none")
    # Routing and lookup calls name buildings, but only maps_show_map attaches a map.
    routing = {
        "name": "maps_get_path",
        "arguments": {"start_id": "TEP", "end_id": "MM"},
    }
    lookup = {
        "name": "maps_search_buildings",
        "arguments": {"query": "baker"},
        "result": "Baker Hall (BH)",
    }
    assert_map([routing], "none")
    assert_map([lookup], "none")


def test_show_map_decides_location() -> None:
    assert_map([_show_map_call("MM")], "@MM")


def test_show_map_decides_directions() -> None:
    assert_map([_show_map_call("WEH", origin="MUD")], "MUD->WEH")


def test_show_map_same_origin_and_destination_is_location() -> None:
    assert_map([_show_map_call("GHC", origin="GHC")], "@GHC")


def test_show_map_invalid_codes() -> None:
    # A call with an unknown destination attaches no map.
    assert_map([_show_map_call("ZZZ")], "none")
    # An unknown origin produces a location map instead of a route.
    assert_map([_show_map_call("GHC", origin="ZZZ")], "@GHC")
    # Arguments of the wrong type are ignored.
    assert_map([_show_map_call(None), _show_map_call(123)], "none")


def test_show_map_last_call_wins() -> None:
    # When the model calls the tool twice, the last call is used.
    assert_map([_show_map_call("MM"), _show_map_call("STE", origin="MUD")], "MUD->STE")


def test_show_map_last_valid_call_wins() -> None:
    # An invalid call after a valid one does not remove the map.
    assert_map([_show_map_call("MM"), _show_map_call("ZZZ")], "@MM")


def test_show_map_outranks_routing_tool_ids() -> None:
    # Earlier lookups may involve other buildings.
    # The explicit map call determines what the user sees.
    calls = [
        {"name": "maps_get_path", "arguments": {"start_id": "TEP", "end_id": "MM"}},
        _show_map_call("GHC", origin="MUD"),
    ]
    assert_map(calls, "MUD->GHC")


def test_show_map_tool_schema_matches_catalog() -> None:
    from cmugpt.maps.buildings import LOCATION_ID_TO_LABEL
    from cmugpt.maps.tool import BuildingCode, build_show_map_tool

    # StrEnum members equal their values.
    # Calling str() avoids a ty error on the dynamically built enum.
    codes = {str(member) for member in BuildingCode}
    if codes != set(LOCATION_ID_TO_LABEL):
        raise AssertionError("BuildingCode enum diverged from the catalog")
    tool = build_show_map_tool()
    if tool.name != "maps_show_map":
        raise AssertionError(f"unexpected tool name {tool.name!r}")
    result = tool.invoke({"destination": "STE", "origin": "MUD"})
    if "Mudge House (MUD)" not in result or "Stever House (STE)" not in result:
        raise AssertionError(f"unexpected tool result {result!r}")


# Queries that ask for a route between two buildings.
DIRECTIONS_QUERIES = [
    "How do I get from Mudge House to Stever House?",
    "how do i get from mudge to stever",
    "directions from gates to the uc",
    "How do I get to Tepper from Morewood Gardens?",
    "route between Porter Hall and Hamburg Hall",
    "walk from GHC to WEH",
    # The origin is the speaker's position rather than a "from" phrase.
    "I'm at Gates, how do I get to Baker?",
    # A distance question names both endpoints of a route.
    "how far is Gates from Donner?",
]

# Queries that ask where one building is.
LOCATION_QUERIES = [
    "Where is Gates?",
    "where's baker hall",
    # "wheres" without an apostrophe.
    "wheres hunt library",
    "Take me to Scaife Hall",
    "can you show me where Posner Hall is",
    "Where is Warner Hall? I need to pay my bill",
    # Both words also appear in MMA's name, so only a curated alias resolves this.
    "Where is Margaret Morrison?",
    "maggie mo",
    # A named interior counts as its building.
    "Where is Sorrells Library?",
    # A room number after a building code still names the building.
    "Where is GHC 4301?",
    # A message that is only a location needs no location phrase.
    "newell simon hall",
    "Wean 5310",
]

# Queries without map intent.
# They lack location intent, name an off-campus place, or mention a building in passing.
ABSTAIN_QUERIES = [
    "Is La Prima open?",
    "What time does the UC gym close?",
    "how do i get to giant eagle from campus",
    "show me my grades",
    "how far along is course registration?",
    "what classes are in Gates this semester",
    "thanks!",
]


def test_map_intent_for_directions_and_locations() -> None:
    # query_has_map_intent decides whether the graph buffers an answer.
    for query in DIRECTIONS_QUERIES + LOCATION_QUERIES:
        if not query_has_map_intent(query):
            raise AssertionError(f"{query!r}: expected map intent")


def test_no_map_intent() -> None:
    for query in ABSTAIN_QUERIES:
        if query_has_map_intent(query):
            raise AssertionError(f"{query!r}: expected no map intent")
