"""Building catalog loaded from buildings.json.

buildings.json maps the building codes that CMU Maps uses to building names.
The system prompt lists the catalog so that the model can translate a place
name into a code.
"""

import json
from pathlib import Path

# buildings.json is package data.
# The path works in both a checkout and an installed wheel.
_BUILDINGS_PATH = Path(__file__).with_name("buildings.json")

# Building names by code.
LOCATION_ID_TO_LABEL: dict[str, str] = json.loads(
    _BUILDINGS_PATH.read_text(encoding="utf-8")
)

# Common nicknames listed in the system prompt.
# The official building names do not include them.
# "hamerschlag" alone refers to the academic hall rather than the dorm.
CURATED_NICKNAMES: list[tuple[str, str]] = [
    ("hamerschlag", "HH"),
    ("maggie mo", "MM"),
    ("margaret morrison", "MM"),
    ("sorrells", "WEH"),
    ("tsb", "TEP"),
    ("uc", "CUC"),
    ("university center", "CUC"),
]
