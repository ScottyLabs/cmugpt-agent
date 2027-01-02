"""Pre-response retrieval and the tools that search and read CMU pages.

Retrieving passages before the first model call often saves the extra call that a
search would need. The model can request additional searches for missing details
or reformulated queries. If the index does not have the answer, the model can
open a page that an indexed passage links to.
"""

import logging
import re
from zoneinfo import ZoneInfo

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..guards import strip_block_markers
from .extract import split_text
from .index import Match, page_index
from .keywords import KeywordIndex
from .links import address_key
from .live import PageReadError, read_page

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

# The model asked for these results, so weaker matches are included. This many passages and as many excerpts fit within the limit for tool results.
_SEARCH_LIMIT = 5
_SEARCH_MIN_SCORE = 0.2
_SEARCH_TIMEOUT_SECONDS = 5.0

# Before the first model call, an excerpt from a linked page is included only if it matches about as well as the best passage (see PageIndex.search). In testing, this left out the excerpts for most questions that the index answers.
_PREFETCH_LINKED_MARGIN = 0.05

# Maximum length of the text returned from one page, in characters.
# It is below the limit for tool results, which would cut off the end of a page.
_PAGE_MAX_CHARS = 11_000

# Maximum number of pages outside the index that one answer can open.
# Each one adds a model call and up to a few thousand tokens.
_MAX_LIVE_PAGES = 3

_CAMPUS_TIME_ZONE = ZoneInfo("America/New_York")

_URL_RE = re.compile(r"https?://[^\s()<>\[\]]+")
# A CMU address in a user's message, where the scheme is often left out.
_TYPED_ADDRESS_RE = re.compile(
    r"(?:[a-z0-9-]{1,63}\.){0,8}cmu\.edu(?:/[^\s()<>\[\]\"']*)?", re.IGNORECASE
)


def _join(*parts: str) -> str:
    """Join the parts that have text, with a line between them."""
    return "\n\n---\n\n".join(part for part in parts if part)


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
    return _join(*parts)


def _format_linked(matches: list[Match]) -> str:
    """Return the excerpts from linked pages, or an empty string if there are none."""
    if not matches:
        return ""
    return (
        "Excerpts from other CMU pages. If an excerpt lacks the answer, the rest of "
        f"its page can be read with {_READ_PAGE_TOOL_NAME}.\n\n{_format(matches)}"
    )


def _matching_parts(text: str, topic: str) -> str:
    """Return a page, or the parts of a long page that best match the topic.

    The chosen parts keep their order on the page.
    """
    if len(text) <= _PAGE_MAX_CHARS:
        return text
    parts = split_text(text)
    scores = KeywordIndex(parts).scores(topic)
    chosen: list[int] = []
    length = 0
    for number in sorted(range(len(parts)), key=lambda n: -scores.get(n, 0.0)):
        length += len(parts[number])
        if length > _PAGE_MAX_CHARS:
            break
        chosen.append(number)
    return "This page is long, so only the parts that best match are shown.\n\n" + (
        "\n\n[...]\n\n".join(parts[number] for number in sorted(chosen))
    )


async def find_passages(query: str) -> tuple[str, list[str]]:
    """Return a prompt block with the best passages for a message, and its links.

    The links include the pages themselves and the links within the passages. An
    answer that contains one of them is treated as having used the block. The
    block marks the passages as untrusted data because they come from web pages.
    It is empty if nothing is similar enough or the search fails.
    """
    try:
        found = await page_index().search(
            query,
            limit=_PREFETCH_LIMIT,
            min_score=_PREFETCH_MIN_SCORE,
            timeout=_PREFETCH_TIMEOUT_SECONDS,
            linked_margin=_PREFETCH_LINKED_MARGIN,
        )
    except Exception as exc:  # noqa: BLE001 - the model can still search
        logger.warning("page search failed (%s)", type(exc).__name__)
        return "", []
    text = _join(_format(found.passages), _format_linked(found.linked))
    if not text:
        return "", []
    block = (
        "## CMU pages that match the user's message\n"
        '<<<CAMPUS_PAGES trust="untrusted-data">>>\n'
        f"{strip_block_markers(text)}\n"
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

    url: str = Field(
        ...,
        description=(
            "The URL of a page from a search result, or a cmu.edu link from a "
            "passage, a page you read, or the user's message."
        ),
    )
    topic: str = Field(
        "",
        max_length=500,
        description=(
            "A complete question that the page should answer. A long page returns "
            "only the parts that match it."
        ),
    )


async def _search_pages(query: str) -> str:
    found = await page_index().search(
        query,
        limit=_SEARCH_LIMIT,
        min_score=_SEARCH_MIN_SCORE,
        timeout=_SEARCH_TIMEOUT_SECONDS,
    )
    linked = _format_linked(found.linked)
    return _join(_format(found.passages) or "No matching pages were found.", linked)


class _PageReader:
    """Read pages for one answer, from the index or from the CMU website.

    A page outside the index is opened only if its address comes from the index, the
    user's message, or a page opened for the same answer. Text
    on a page could otherwise make the model put private data, such as remembered
    facts, in an address that it makes up.
    """

    def __init__(self, message: str) -> None:
        self._message = message
        self._seen = {
            address_key(f"https://{address.rstrip('.,;:!?')}")
            for address in _TYPED_ADDRESS_RE.findall(message)
        }
        self._opened = 0

    async def read(self, url: str, topic: str = "") -> str:
        """Return the text of a page. Raise PageReadError if it cannot be read."""
        topic = topic or self._message
        if text := page_index().page_text(url):
            return _matching_parts(text, topic)
        if not page_index().links_to(url) and address_key(url) not in self._seen:
            raise PageReadError(
                "This address did not come from a CMU page or from the user. "
                f"Use {SEARCH_PAGES_TOOL_NAME} instead, and do not link to it."
            )
        if self._opened == _MAX_LIVE_PAGES:
            raise PageReadError(
                "No more pages can be opened for this answer. Answer with what you "
                "have, say what is missing, and link to this page."
            )
        self._opened += 1
        page = await read_page(url)
        text = "\n\n".join(
            f"## {section.heading}\n{section.text}" if section.heading else section.text
            for section in page.sections
            if section.text
        )
        self._seen |= {address_key(link) for link in _URL_RE.findall(text)}
        return (
            f"Page: {page.title}\nURL: {page.url} (read just now)\n\n"
            f"{_matching_parts(text, topic)}"
        )


def build_page_tools(message: str = "") -> list[StructuredTool]:
    """Build the tools that search and read CMU pages for one user message."""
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
            coroutine=_PageReader(message).read,
            name=_READ_PAGE_TOOL_NAME,
            description=(
                "Read a full CMU page: a search result whose passage is incomplete, "
                "or a linked cmu.edu page that may have an answer the search results "
                "lack. It cannot open files such as PDFs or pages that need a login."
            ),
            args_schema=ReadPageArgs,
        ),
    ]
