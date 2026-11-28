"""The maps_show_map tool, which the model calls to attach a campus map.

The model decides whether an answer needs a map and which buildings it shows.
The tool's arguments are limited to catalog building codes, and the map guard
in maps/inference.py validates them again before building the URL. The tool
itself returns only a confirmation message.

This module is separate from maps/inference.py so that inference has no
LangChain dependency.
"""

from enum import StrEnum

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from .buildings import LOCATION_ID_TO_LABEL
from .inference import SHOW_MAP_TOOL_NAME

# Enum member names carry a prefix, since codes such as 2SC are not valid identifiers.
# The JSON schema and the model's arguments use the plain codes.
BuildingCode = StrEnum(
    "BuildingCode",
    {f"B_{code}": code for code in sorted(LOCATION_ID_TO_LABEL)},
)


class ShowMapArgs(BaseModel):
    """Arguments for maps_show_map."""

    model_config = ConfigDict(extra="forbid")

    destination: BuildingCode = Field(
        ...,
        description="Building the user asked about; the map centers on it.",
    )
    origin: BuildingCode | None = Field(
        default=None,
        description=(
            "Starting point of a walking route. Set ONLY when the user stated "
            "or clearly implied where they are starting from (possibly in an "
            "earlier message); otherwise omit it."
        ),
    )


def _label(code: str) -> str:
    """Return the building name for a code, or the code if it is unknown."""
    return LOCATION_ID_TO_LABEL.get(code, code)


def _show_map(destination: str, origin: str | None = None) -> str:
    # LangChain passes validated StrEnum members, which are also strings.
    dest = str(destination)
    src = str(origin) if origin is not None else None
    if src and src != dest:
        return (
            f"Map attached: route from {_label(src)} ({src}) "
            f"to {_label(dest)} ({dest})."
        )
    return f"Map attached: {_label(dest)} ({dest})."


def build_show_map_tool() -> StructuredTool:
    """Build the map tool, which is bound whenever maps are enabled."""
    return StructuredTool.from_function(
        func=_show_map,
        name=SHOW_MAP_TOOL_NAME,
        description=(
            "Attach the interactive campus map to your answer: one building, "
            "or a walking route when `origin` is also set. Call it whenever "
            "the user asks where something is, how to get somewhere, or what "
            "is near a place, including a terse 'X to Y' message when X and "
            "Y are campus buildings or building codes - that is a route "
            "request. When a campus location is involved, prefer "
            "showing the map. It only displays the map - it returns no data, "
            "so still call data tools for hours, menus, rooms, or courses."
        ),
        args_schema=ShowMapArgs,
    )
