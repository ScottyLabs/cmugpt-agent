"""Pre-response retrieval and search tools for indexed CMU pages.

Retrieving passages before the first model call often saves the extra call that a
search would need. The model can request additional searches for missing details
or reformulated queries.
"""

import logging
import re
from zoneinfo import ZoneInfo

from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel, Field

from ..guards import strip_block_markers
from .index import Match, page_index

logger = logging.getLogger(__name__)

# The guide_ prefix places the tools in the group that the user can disable.
SEARCH_PAGES_TOOL_NAME = "guide_search_pages"
_READ_PAGE_TOOL_NAME = "guide_read_page"

# Passages retrieved for every message, if they are similar enough to it.
# The threshold filters out weak matches but does not guarantee relevance.
# In testing, most messages unrelated to any page scored below it.
_PREFETCH_LIMIT = 4
_PREFETCH_MIN_SCORE = 0.3
# Maximum time for this search, in seconds. It delays the start of every answer.
_PREFETCH_TIMEOUT_SECONDS = 1.5

# The model asked for these results, so weaker matches are included.
_SEARCH_LIMIT = 6
_SEARCH_MIN_SCORE = 0.2
_SEARCH_TIMEOUT_SECONDS = 5.0

_CAMPUS_TIME_ZONE = ZoneInfo("America/New_York")

_URL_RE = re.compile(r"https?://[^\s()<>\[\]]+")


def _format(matches: list[Match]) -> str:
    """Return the passages with the page to cite and the date it was read."""
    parts = []
    for match in matches:
        passage = match.passage
        heading = f" > {passage.heading}" if passage.heading else ""
        read_on = passage.read_at.astimezone(_CAMPUS_TIME_ZONE)
        parts.append(
            f"Page: {passage.title}{heading}\n"
            f"URL: {passage.url} (read {read_on:%b %-d, %Y})\n"
            f"{passage.text}"
        )
    return "\n\n---\n\n".join(parts)


async def find_passages(query: str) -> tuple[str, list[str]]:
    """Return a prompt block with the best passages for a message, and its links.

    The links include the pages themselves and the links within the passages. An
    answer that contains one of them is treated as having used the block. The
    block marks the passages as untrusted data because they come from web pages.
    It is empty if nothing is similar enough or the search fails.
    """
    try:
        matches = await page_index().search(
            query,
            limit=_PREFETCH_LIMIT,
            min_score=_PREFETCH_MIN_SCORE,
            timeout=_PREFETCH_TIMEOUT_SECONDS,
        )
    except Exception as exc:  # noqa: BLE001 - the model can still search
        logger.warning("page search failed (%s)", type(exc).__name__)
        return "", []
    if not matches:
        return "", []
    block = (
        "## CMU pages that match the user's message\n"
        '<<<CAMPUS_PAGES trust="untrusted-data">>>\n'
        f"{strip_block_markers(_format(matches))}\n"
        "<<<END_CAMPUS_PAGES>>>"
    )
    return block, list(dict.fromkeys(_URL_RE.findall(block)))


class SearchPagesArgs(BaseModel):
    """Arguments for guide_search_pages."""

    query: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description=(
            "A complete question or phrase, for example 'late fee for dropping "
            "a class'. Include the topic of the conversation."
        ),
    )


class ReadPageArgs(BaseModel):
    """Arguments for guide_read_page."""

    url: str = Field(..., description="The URL of a page from a search result.")


async def _search_pages(query: str) -> str:
    matches = await page_index().search(
        query,
        limit=_SEARCH_LIMIT,
        min_score=_SEARCH_MIN_SCORE,
        timeout=_SEARCH_TIMEOUT_SECONDS,
    )
    return _format(matches) or "No matching pages were found."


async def _read_page(url: str) -> str:
    text = page_index().page_text(url)
    if not text:
        raise ToolException("This page is not in the index.")
    return text


def build_page_tools() -> list[StructuredTool]:
    """Build the tools that search and read the indexed pages."""
    return [
        StructuredTool.from_function(
            coroutine=_search_pages,
            name=SEARCH_PAGES_TOOL_NAME,
            description=(
                "Search the student guide and official CMU pages: the academic "
                "calendar and deadlines, registration, housing and maintenance, "
                "dining plans, ID cards, printing, wifi, libraries and their "
                "hours, gyms, health, parking, shuttles, offices, clubs, and "
                "policies. Returns passages with the page to cite."
            ),
            args_schema=SearchPagesArgs,
        ),
        StructuredTool.from_function(
            coroutine=_read_page,
            name=_READ_PAGE_TOOL_NAME,
            description=(
                "Read the full indexed text of a search result when the returned "
                "passage is incomplete or missing a detail."
            ),
            args_schema=ReadPageArgs,
        ),
    ]
