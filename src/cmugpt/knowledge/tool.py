"""Pre-response retrieval and the tools that search and read CMU pages.

Retrieving content before the first model call often saves the extra call that a search
would need. The model can request additional searches for missing details or reformulated
queries. If the retrieved content lacks the answer, the model can read a CMU page that it
found in the index, in the user's message, or on a page that it read earlier in the turn.
"""

import logging
import re
from collections.abc import Iterable
from zoneinfo import ZoneInfo

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from ..guards import strip_block_markers
from .extract import split_text
from .index import LinkedMatch, Passage, page_index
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

# Limits for searches that the model requests, which accept weaker matches. The character limits apply to the excerpts of the first, second, and third linked page.
_SEARCH_LIMIT = 5
_SEARCH_LINKED_CHARS = (2_000, 1_000, 1_000)
_SEARCH_MIN_SCORE = 0.2
_SEARCH_TIMEOUT_SECONDS = 5.0

# Prefetch budgets for passages and linked-page excerpts, based on their relative relevance. Each budget has the number of passages and the maximum characters from each linked page. It applies if a linked page is close to the best passage. On 432 practice questions, these budgets showed the answer 346 times with less text, compared with 319 times for four passages and short excerpts.
_LINKED_IS_MUCH_BETTER = (1, (3_000, 1_000, 1_000, 1_000))
_LINKED_IS_BETTER = (2, (3_000, 1_000, 1_000, 1_000))
_LINKED_IS_CLOSE = (3, (2_000, 1_000))
# Minimum similarity lead over the best passage for a linked page to be much better.
_MUCH_BETTER_MARGIN = 0.05

# Maximum text returned from one page, in characters. It is below the limit for tool results, which would cut off the end of a page.
_PAGE_MAX_CHARS = 11_000

# Maximum number of live page reads per turn.
# Each one can add a model call and up to a few thousand tokens.
_MAX_LIVE_PAGES = 3

_CAMPUS_TIME_ZONE = ZoneInfo("America/New_York")

_URL_RE = re.compile(r"https?://[^\s()<>\[\]]+")
# A CMU URL in a user's message, where the scheme is often left out.
_TYPED_ADDRESS_RE = re.compile(
    r"(?:[a-z0-9-]{1,63}\.){0,8}cmu\.edu(?:/[^\s()<>\[\]\"']*)?", re.IGNORECASE
)


def _join(*parts: str) -> str:
    """Join the nonempty parts with a horizontal rule between them."""
    return "\n\n---\n\n".join(part for part in parts if part)


def _format(passage: Passage, text: str) -> str:
    """Format page text with its title, citation URL, and fetch date."""
    heading = f" > {passage.heading}" if passage.heading else ""
    read_on = passage.read_at.astimezone(_CAMPUS_TIME_ZONE)
    return (
        f"Page: {passage.title}{heading}\n"
        f"URL: {passage.url} (read {read_on:%b %-d, %Y})\n"
        f"{text}"
    )


def _matching_parts(text: str, topic: str) -> str:
    """Return the text of a page, or the excerpts of a long page that match the topic.

    The excerpts keep their order on the page.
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
    return "This page is long, so only the most relevant sections are shown.\n\n" + (
        "\n\n[...]\n\n".join(parts[number] for number in sorted(chosen))
    )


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
            "A complete question to answer using this page. For long pages, only "
            "relevant sections are returned."
        ),
    )


class _PageReader:
    """Read pages during one turn, from the index or from the CMU website.

    A page is fetched live only if its URL comes from the index, the user's message, or a
    page read earlier in the turn. Text on a page could otherwise make the model send
    private data, such as remembered facts, in a URL that it makes up.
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
                "This URL did not come from a CMU page or the user's message. "
                f"Use {SEARCH_PAGES_TOOL_NAME} instead, and do not link to this URL."
            )
        if self._opened == _MAX_LIVE_PAGES:
            raise PageReadError(
                "No more pages can be read for this response. Answer with the "
                "information you have, say what is missing, and link to this page."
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


class PageLookup:
    """Search and read CMU pages during one turn.

    It tracks the passages and excerpts that the model has seen, so that later searches
    return new ones. Each turn needs its own instance, because another conversation with
    the same question has not seen them.
    """

    def __init__(self, message: str) -> None:
        self._message = message
        # Passages by their key, and excerpts by their page and position.
        self._shown: set[str | tuple[str, int]] = set()

    def _passages(self, passages: list[Passage]) -> list[str]:
        """Format the passages that were not shown yet, and mark them as shown."""
        new = [passage for passage in passages if passage.key not in self._shown]
        self._shown.update(passage.key for passage in new)
        return [_format(passage, passage.text) for passage in new]

    def _linked(self, matches: list[LinkedMatch], limits: Iterable[int]) -> str:
        """Format the best excerpts of each linked page that were not shown yet.

        `limits` has the maximum number of characters for each page.
        """
        parts: list[str] = []
        for match, max_chars in zip(matches, limits, strict=False):
            url = match.page.url
            chosen: list[tuple[int, str]] = []
            length = 0
            for position, text in match.excerpts:
                if (url, position) in self._shown:
                    continue
                length += len(text)
                if length > max_chars:
                    break
                chosen.append((position, text))
            if not chosen:
                continue
            self._shown.update((url, position) for position, _ in chosen)
            # Restore the order of the excerpts on the page.
            texts = [text for _, text in sorted(chosen)]
            parts.append(_format(match.page, "\n\n[...]\n\n".join(texts)))
        if not parts:
            return ""
        return (
            "Excerpts from other CMU pages. If an excerpt lacks the answer, use "
            f"{_READ_PAGE_TOOL_NAME} to read more of its page.\n\n{_join(*parts)}"
        )

    async def prefetch(self) -> tuple[str, list[str]]:
        """Return a prompt block with the content that matches the message, and its URLs.

        The URLs include the pages themselves and the links in their text. An answer
        that contains one of them is treated as having used the block. The block marks
        the text as untrusted data because it comes from web pages. It is empty if
        nothing is similar enough or the search fails.
        """
        try:
            found = await page_index().search(
                self._message,
                limit=_PREFETCH_LIMIT,
                min_score=_PREFETCH_MIN_SCORE,
                timeout=_PREFETCH_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001 - the model can still search
            logger.warning("page search failed (%s)", type(exc).__name__)
            return "", []
        count, limits = _PREFETCH_LIMIT, ()
        if any(match.is_close for match in found.linked):
            best_passage = max((match.score for match in found.passages), default=0.0)
            lead = max(match.score for match in found.linked) - best_passage
            if lead > _MUCH_BETTER_MARGIN:
                count, limits = _LINKED_IS_MUCH_BETTER
            elif lead > 0:
                count, limits = _LINKED_IS_BETTER
            else:
                count, limits = _LINKED_IS_CLOSE
        text = _join(
            *self._passages([match.passage for match in found.passages[:count]]),
            self._linked(found.linked, limits),
        )
        if not text:
            return "", []
        block = (
            "## CMU pages that match the user's message\n"
            '<<<CAMPUS_PAGES trust="untrusted-data">>>\n'
            f"{strip_block_markers(text)}\n"
            "<<<END_CAMPUS_PAGES>>>"
        )
        return block, list(dict.fromkeys(_URL_RE.findall(block)))

    async def search(self, query: str) -> str:
        """Return the matches that were not shown earlier in the turn."""
        found = await page_index().search(
            query,
            limit=_SEARCH_LIMIT,
            min_score=_SEARCH_MIN_SCORE,
            timeout=_SEARCH_TIMEOUT_SECONDS,
        )
        if not found.passages and not found.linked:
            return "No matching pages were found."
        text = _join(
            *self._passages([match.passage for match in found.passages]),
            self._linked(found.linked, _SEARCH_LINKED_CHARS),
        )
        return text or (
            "No additional results. The best matches are already available in the "
            "context message or earlier tool results."
        )

    def tools(self) -> list[StructuredTool]:
        """Build the tools that search and read CMU pages."""
        return [
            StructuredTool.from_function(
                coroutine=self.search,
                name=SEARCH_PAGES_TOOL_NAME,
                description=(
                    "Search the student guide and official CMU pages: the academic "
                    "calendar and deadlines, registration, housing and maintenance, "
                    "dining plans, ID cards, printing, wifi, libraries and their "
                    "hours, gyms, health, parking, shuttles, offices, clubs, and "
                    "policies. Returns passages and excerpts with the page to cite."
                ),
                args_schema=SearchPagesArgs,
            ),
            StructuredTool.from_function(
                coroutine=_PageReader(self._message).read,
                name=_READ_PAGE_TOOL_NAME,
                description=(
                    "Read a CMU page when the retrieved passages are incomplete or a "
                    "known linked page may contain the answer. It cannot open files such "
                    "as PDFs or pages that require a login."
                ),
                args_schema=ReadPageArgs,
            ),
        ]
