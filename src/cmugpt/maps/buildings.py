"""Building catalog loaded from buildings.json.

buildings.json maps building codes to names. Aliases such as "scott" and "scott
hall" are generated when the catalog loads, which keeps the data file small and
easy to edit. CMU Maps identifies buildings by code, so lookups return both the
code and the name.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

# buildings.json is package data.
# The path works in both a checkout and an installed wheel.
_BUILDINGS_PATH = Path(__file__).with_name("buildings.json")


def _buildings_path() -> Path | None:
    """Return the catalog path, or None if the file is missing."""
    return _BUILDINGS_PATH if _BUILDINGS_PATH.is_file() else None


# Generic trailing words that are dropped to create a shorter alias.
# For example, "scott hall" also matches "scott".
_GENERIC_SUFFIX = {
    "hall",
    "house",
    "center",
    "centers",
    "building",
    "buildings",
    "complex",
    "tower",
    "towers",
    "apartments",
    "apartment",
    "gardens",
    "garden",
    "wing",
    "annex",
    "residence",
    "institute",
    "library",
    "quad",
}
# Words too generic to be an alias on their own.
_STOPWORDS = _GENERIC_SUFFIX | {
    "the",
    "of",
    "and",
    "university",
    "college",
    "school",
    "north",
    "south",
    "east",
    "west",
    "a",
    "at",
    "for",
    "s",
}
# Curated aliases, which take precedence over generated ones.
# "hamerschlag" alone refers to the academic hall rather than the dorm.
# "margaret morrison" shares its words with MMA, so no alias is generated for it.
_EXTRA_ALIASES: dict[str, str] = {
    "uc": "CUC",
    "university center": "CUC",
    "tsb": "TEP",
    "hamerschlag": "HH",
    "margaret morrison": "MM",
    "maggie mo": "MM",
    # Well-known rooms, mapped to the building that contains them.
    "sorrells": "WEH",
}

# Fallback catalog used when buildings.json is missing or invalid.
_FALLBACK_CODE_TO_NAME = {
    "GHC": "Gates & Hillman Centers",
    "CUC": "Cohon University Center",
    "WEH": "Wean Hall",
    "DH": "Doherty Hall",
    "BH": "Baker Hall",
    "PH": "Porter Hall",
    "NSH": "Newell-Simon Hall",
    "SC": "Scott Hall",
    "HH": "Hamerschlag Hall",
    "TEP": "Tepper Building",
    "HL": "Hunt Library",
    "MM": "Margaret Morrison Carnegie Hall",
    "MUD": "Mudge House",
    "DON": "Donner House",
}


def normalize(text: str) -> str:
    """Lowercase the text, replace "&" with "and", and convert punctuation to spaces.

    Aliases and queries are both normalized this way so they can be compared
    directly.
    """
    lowered = text.lower().replace("&", " and ")
    lowered = re.sub(r"[^a-z0-9 ]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def _build_index(
    code_to_name: dict[str, str],
) -> tuple[list[tuple[str, str, str]], dict[str, str]]:
    """Build the alias list and the code-to-name map from the catalog.

    Sort aliases longest first, and omit any alias that could refer to more
    than one building.
    """
    alias_to_codes: dict[str, set[str]] = {}
    single_word_to_codes: dict[str, set[str]] = {}

    def add(alias: str, code: str) -> None:
        if alias:
            alias_to_codes.setdefault(alias, set()).add(code)

    # Register each building's name, code, and shortened name as aliases.
    for code, name in code_to_name.items():
        normalized = normalize(name)
        add(normalized, code)
        if len(code) >= 3:
            # Register codes of three or more characters as aliases.
            # Two-character codes collide with ordinary words.
            add(code.lower(), code)
        words = normalized.split()
        stripped = words[:]
        while len(stripped) > 1 and stripped[-1] in _GENERIC_SUFFIX:
            stripped = stripped[:-1]
        if stripped != words:
            add(" ".join(stripped), code)
        for token in words:
            if token not in _STOPWORDS and len(token) >= 3:
                single_word_to_codes.setdefault(token, set()).add(code)

    # Add single-word aliases that refer to exactly one building.
    for word, codes in single_word_to_codes.items():
        if len(codes) == 1:
            add(word, next(iter(codes)))

    # Curated aliases replace any generated alias with the same text.
    for alias, code in _EXTRA_ALIASES.items():
        if code in code_to_name:
            alias_to_codes[normalize(alias)] = {code}

    # Keep only the aliases that identify a single building.
    known = [
        (alias, next(iter(codes)), code_to_name[next(iter(codes))])
        for alias, codes in alias_to_codes.items()
        if len(codes) == 1
    ]
    # Sort the longest aliases first so "scott hall" matches before "scott".
    known.sort(key=lambda item: -len(item[0]))
    return known, dict(code_to_name)


@lru_cache(maxsize=1)
def load_location_index() -> tuple[tuple[tuple[str, str, str], ...], dict[str, str]]:
    """Load buildings.json and return the alias list and the code-to-name map.

    Cache the result. Use the fallback catalog if the file cannot be read.
    """
    path = _buildings_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8")) if path else None
    except (OSError, json.JSONDecodeError):
        raw = None
    # Use the fallback catalog if the file is missing or invalid.
    catalog = raw if isinstance(raw, dict) and raw else _FALLBACK_CODE_TO_NAME
    code_to_name = {
        str(code): str(name)
        for code, name in catalog.items()
        if isinstance(code, str) and isinstance(name, str) and name.strip()
    }
    known, id_to_label = _build_index(code_to_name)
    return tuple(known), id_to_label


_known, LOCATION_ID_TO_LABEL = load_location_index()
KNOWN_CMU_LOCATIONS: list[tuple[str, str, str]] = list(_known)

# Curated nicknames listed in the system prompt.
# The official building names do not include them.
CURATED_NICKNAMES: list[tuple[str, str]] = sorted(
    (alias, code) for alias, code in _EXTRA_ALIASES.items()
)
