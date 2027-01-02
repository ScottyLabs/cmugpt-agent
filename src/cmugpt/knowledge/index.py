"""Search index of the student guide and CMU pages.

The student guide and the pages listed in pages.json are split into passages, and each
passage has its own embedding. Linked pages are found by following links from the
listed pages and by crawling the websites in departments.json and offices.json. Each
linked page has one embedding of its title, headings, and opening text, and keyword
search covers its text in short excerpts.

Searches combine semantic and keyword rankings. Semantic search matches meaning, and
keyword search finds exact details such as names and room numbers.

The guide and the listed pages refresh daily, and the linked pages refresh weekly. A
listed page that was deleted or taken off the list is removed at the next refresh. Any
other page that cannot be fetched is kept for 14 days, because the failure may be
temporary.

The index is kept in memory. It is persisted in PostgreSQL so that a restart does not
fetch and embed every page again. Passages are stored separately from user memory,
because thousands of them in the same vector index could crowd out a user's own facts.
"""

import asyncio
import contextlib
import hashlib
import heapq
import json
import logging
import re
from array import array
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from itertools import accumulate, chain
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
import numpy.typing as npt
from psycopg import AsyncConnection, sql

from .. import openai_api
from ..mcp_client import get_connection
from ..memory.store import database_pool
from ..settings import get_settings
from .extract import (
    Section,
    parse_calendar,
    parse_html,
    parse_markdown,
    split_spans,
    to_passages,
)
from .keywords import KeywordIndex
from .links import address_key, find_linked_pages
from .live import USER_AGENT, LivePage

logger = logging.getLogger(__name__)

# Embedding settings.
# The vectors are shorter than those of user memory to keep in-memory search fast.
# They are accurate enough for an index of this size.
_EMBED_MODEL = "text-embedding-3-large"
_EMBED_DIMS = 1024
_EMBED_TIMEOUT_SECONDS = 30.0
_BATCH_SIZE = 32
# Rate at which text is sent through the relay, in bytes per second.
# This is 80% of the relay's limit, which leaves capacity for user searches.
_RELAY_BYTES_PER_SECOND = 8_700
# After an HTTP 429 response, wait for the rate limit to reset, then continue at a lower rate.
_RATE_LIMIT_WAIT_SECONDS = 60.0
_RATE_LIMIT_SLOWDOWN = 0.75
_MAX_REFUSED_REQUESTS = 10

# Time between refreshes, and the retry delay after a failed refresh.
REFRESH_INTERVAL = timedelta(days=1)
_RETRY_DELAY = timedelta(minutes=15)

_FETCH_TIMEOUT_SECONDS = 20.0
_MAX_CONCURRENT_FETCHES = 4
# Larger responses are skipped. The largest listed page is about 150 KB.
_MAX_PAGE_BYTES = 3 * 1024 * 1024

# Treat text repeated across this many pages as site navigation or footer content.
_BOILERPLATE_PAGES = 5

# Maximum number of passages from one page in a search result.
_MAX_PER_PAGE = 3

_GUIDE_URL = "https://cmu.guide"

_LINKED_REFRESH_INTERVAL = timedelta(days=7)
# Number of rows to fetch from PostgreSQL at a time.
_ROWS_PER_READ = 100
# How long to keep a page that cannot be fetched.
_UNREADABLE_PAGE_LIFETIME = timedelta(days=14)
# Maximum text stored for each linked page, in characters. Few pages are longer.
_LINKED_PAGE_MAX_CHARS = 100_000
# Maximum length of a linked-page excerpt, in characters.
_EXCERPT_CHARS = 1_000
# Character limits for the headings and opening text used in linked-page embeddings.
# Longer descriptions showed little improvement in retrieval accuracy.
_DESCRIPTION_HEADING_CHARS = 600
_DESCRIPTION_TEXT_CHARS = 500

# Number of candidates per ranking, and the reciprocal rank fusion constant.
# 60 is a common default for the constant.
_COMBINED_CANDIDATES = 60
_RANK_OFFSET = 60
# A linked page is close to the best passage if its similarity is at most this much lower, or if its keyword score is at least as high. In testing, most questions that the listed pages answer had no close linked page.
_CLOSE_MARGIN = 0.05

_LINK_RE = re.compile(r"\[([^\[\]]*)\]\((https?://[^)\s\[]+)\)")

_Vector = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Passage:
    """An indexed passage and its citation URL."""

    url: str
    title: str
    heading: str
    text: str
    # Time at which the page was fetched.
    read_at: datetime
    # Optional text used for embedding instead of the heading and body.
    topic: str = ""

    @property
    def key(self) -> str:
        """Compute a stable passage key to reuse embeddings for unchanged content."""
        content = "\n".join((self.url, self.heading, self.search_text))
        return hashlib.sha256(content.encode()).hexdigest()

    @property
    def search_text(self) -> str:
        """Return the text used for semantic search."""
        return f"{self.title}\n{self.topic or f'{self.heading}\n{self.text}'}"


@dataclass(frozen=True)
class Match:
    """A passage and its similarity to the query, from -1 to 1."""

    passage: Passage
    score: float


@dataclass(frozen=True)
class LinkedMatch:
    """A linked page that matches a query."""

    page: Passage
    score: float
    # Whether the page matches about as well as the best passage.
    is_close: bool
    # Excerpts as (position on the page, text), from the best match to the worst.
    excerpts: list[tuple[int, str]]


@dataclass(frozen=True)
class SearchResult:
    """The passages and linked pages that match a query, best first."""

    passages: list[Match]
    linked: list[LinkedMatch]


@dataclass(frozen=True)
class _Page:
    """Fetched page content and source metadata."""

    url: str
    title: str
    sections: list[Section]
    max_passages: int | None = None
    links: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class _Fetched:
    """Fetch results for either the official CMU pages or the student guide.

    A previously indexed page that is in neither field was deleted or is no longer
    listed. If no page could be read, the whole source is treated as unavailable.
    """

    pages: list[_Page]
    # URLs of pages that could not be fetched but may still exist.
    unavailable: set[str]

    def may_have(self, passage: Passage) -> bool:
        """Return whether the page of an indexed passage may still exist."""
        if not self.pages:
            return True
        oldest = datetime.now(UTC) - _UNREADABLE_PAGE_LIFETIME
        return passage.url in self.unavailable and passage.read_at > oldest


async def _embed(texts: list[str], timeout: float) -> list[_Vector]:
    """Return the embedding of each text."""
    response = await openai_api.post(
        "embeddings",
        {"model": _EMBED_MODEL, "dimensions": _EMBED_DIMS, "input": texts},
        timeout=timeout,
    )
    response.raise_for_status()
    return [
        np.array(entry["embedding"], dtype=np.float32)
        for entry in response.json()["data"]
    ]


async def _read_official_page(
    client: httpx.AsyncClient, entry: dict[str, Any]
) -> _Page:
    """Fetch one page listed in pages.json.

    `source` is the URL to fetch if it differs from the page to cite.
    `max_passages` keeps only the start of a long page.
    """
    url = entry["url"]
    response = await client.get(entry.get("source", url))
    response.raise_for_status()
    if len(response.content) > _MAX_PAGE_BYTES:
        raise ValueError("the page is too large")
    if "text/calendar" in response.headers.get("content-type", ""):
        return _Page(url, "Academic Calendar", parse_calendar(response.text))
    page = parse_html(response.text, str(response.url))
    limit = entry.get("max_passages")
    return _Page(url, page.title, page.sections, limit, page.links)


def _official_entries() -> list[dict[str, Any]]:
    """Return the entries of pages.json."""
    return json.loads(Path(__file__).with_name("pages.json").read_text())


async def _read_official_pages() -> _Fetched:
    """Fetch the pages listed in pages.json."""
    entries = _official_entries()
    limit = asyncio.Semaphore(_MAX_CONCURRENT_FETCHES)
    unavailable: set[str] = set()

    async with httpx.AsyncClient(
        timeout=_FETCH_TIMEOUT_SECONDS,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:

        async def read(entry: dict[str, Any]) -> _Page | None:
            async with limit:
                try:
                    return await _read_official_page(client, entry)
                except (httpx.HTTPError, ValueError) as exc:
                    status = (
                        exc.response.status_code
                        if isinstance(exc, httpx.HTTPStatusError)
                        else None
                    )
                    if status not in (httpx.codes.NOT_FOUND, httpx.codes.GONE):
                        unavailable.add(entry["url"])
                    logger.warning(
                        "cannot index %s (%s)",
                        entry["url"],
                        status or type(exc).__name__,
                    )
                    return None

        pages = await asyncio.gather(*(read(entry) for entry in entries))
    return _Fetched([page for page in pages if page is not None], unavailable)


async def _read_guide_pages() -> _Fetched:
    """Fetch the student guide through the MCP server."""
    unavailable: set[str] = set()
    connection = get_connection()
    if connection is None:
        return _Fetched([], unavailable)

    async def call(name: str, arguments: dict[str, Any]) -> Any:
        result = await connection.call_tool(name, arguments)
        text = "".join(getattr(part, "text", "") for part in result.content)
        if result.isError:
            raise ValueError(f"{name} failed")
        return json.loads(text)

    limit = asyncio.Semaphore(_MAX_CONCURRENT_FETCHES)

    async def read(path: str) -> _Page | None:
        name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        url = f"{_GUIDE_URL}/" if name == "index" else f"{_GUIDE_URL}/{name}/"
        async with limit:
            try:
                page = await call("guide_get_page", {"path": path})
            except Exception as exc:  # noqa: BLE001 - skip this page
                logger.warning("cannot index %s (%s)", path, type(exc).__name__)
                unavailable.add(url)
                return None
        return _Page(
            url, f"CMU Guide: {page['title']}", parse_markdown(page["content"])
        )

    try:
        listing = await call("guide_list_pages", {})
    except Exception as exc:  # noqa: BLE001 - continue with the official pages
        logger.warning("cannot list the guide pages (%s)", type(exc).__name__)
        return _Fetched([], unavailable)
    # Files outside this folder, such as the README, are not published pages.
    paths = [page["path"] for page in listing if "src/pages/" in page["path"]]
    pages = await asyncio.gather(*(read(path) for path in paths))
    return _Fetched([page for page in pages if page is not None], unavailable)


def _without_boilerplate(pages: list[_Page]) -> list[_Page]:
    """Remove text that repeats across the pages of a site, such as menus and footers."""

    def lines(page: _Page) -> set[str]:
        return {line for s in page.sections for line in s.text.split("\n")}

    counts = Counter(
        (urlparse(page.url).netloc, line) for page in pages for line in lines(page)
    )

    def keep(page: _Page, line: str) -> bool:
        return counts[urlparse(page.url).netloc, line] < _BOILERPLATE_PAGES

    return [
        replace(
            page,
            sections=[
                replace(
                    section,
                    text="\n".join(
                        x for x in section.text.split("\n") if keep(page, x)
                    ),
                )
                for section in page.sections
            ],
        )
        for page in pages
    ]


def _passages_of(pages: list[_Page], read_at: datetime) -> list[Passage]:
    """Split the pages into passages."""
    return [
        Passage(
            page.url, page.title, section.heading, section.text, read_at, section.topic
        )
        for page in pages
        for section in to_passages(page.sections)[: page.max_passages]
    ]


def _linked_passage(url: str, page: LivePage, read_at: datetime) -> Passage:
    """Convert a linked page to a single passage.

    Its embedding covers only the title, headings, and opening text.
    """
    headings = "; ".join(dict.fromkeys(s.heading for s in page.sections if s.heading))
    text = "\n".join(
        f"## {section.heading}\n{section.text}" if section.heading else section.text
        for section in page.sections
    )
    # Keep the text of each link without its URL.
    text = _LINK_RE.sub(r"\1", text)[:_LINKED_PAGE_MAX_CHARS]
    start = " ".join(section.text for section in page.sections)
    start = " ".join(_LINK_RE.sub(r"\1", start).split())
    description = (
        f"{headings[:_DESCRIPTION_HEADING_CHARS]}\n{start[:_DESCRIPTION_TEXT_CHARS]}"
    )
    return Passage(url, page.title, "", text, read_at, description)


def _combine(*rankings: list[int]) -> list[int]:
    """Combine search rankings using reciprocal rank fusion."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for place, item in enumerate(ranking[:_COMBINED_CANDIDATES]):
            scores[item] = scores.get(item, 0.0) + 1 / (_RANK_OFFSET + place)
    return sorted(scores, key=lambda item: scores[item], reverse=True)


class _Contents:
    """The searchable contents of the index.

    They do not change after construction, so a search can run in a thread while the
    index refreshes.
    """

    def __init__(
        self,
        passages: Iterable[Passage] = (),
        vectors: dict[str, _Vector] | None = None,
        linked: Iterable[Passage] = (),
    ) -> None:
        # Two pages can share a passage key only if they are the same page.
        unique = {passage.key: passage for passage in passages}
        indexed = {address_key(passage.url) for passage in unique.values()}
        others = {
            page.key: page for page in linked if address_key(page.url) not in indexed
        }
        self.passages = list(unique.values())
        self.linked = list(others.values())
        keys = (*unique, *others)
        # One row per passage, followed by one row per linked page.
        self._matrix = np.array([(vectors or {})[key] for key in keys], np.float32)
        # Reuse views of the embedding matrix to avoid duplicating vectors in memory.
        self.vectors: dict[str, _Vector] = {
            key: self._matrix[row] for row, key in enumerate(keys)
        }

        # Store excerpt offsets instead of duplicating page text in memory.
        self._spans = [split_spans(page.text, _EXCERPT_CHARS) for page in self.linked]
        # Map each excerpt to its page, and each page to its first excerpt.
        self._excerpt_pages = array(
            "I", (n for n, spans in enumerate(self._spans) for _ in spans)
        )
        self._first_excerpts = array(
            "I", accumulate((len(spans) for spans in self._spans), initial=0)
        )
        # Passages and excerpts share an index so that their BM25 scores are comparable.
        self._keywords = KeywordIndex(
            chain(
                (f"{p.title}\n{p.heading}\n{p.topic or p.text}" for p in self.passages),
                (
                    f"{page.title}\n{page.text[start:end]}"
                    for page, spans in zip(self.linked, self._spans, strict=True)
                    for start, end in spans
                ),
            )
        )
        self.link_keys = {
            address_key(url)
            for passage in self.passages
            for _, url in _LINK_RE.findall(passage.text)
        } | {address_key(page.url) for page in self.linked}

    def search(
        self,
        query: str,
        target: _Vector,
        *,
        limit: int,
        min_score: float,
    ) -> SearchResult:
        """Rank passages and linked pages by similarity and keyword scores."""
        passage_words: dict[int, float] = {}
        # Keyword scores of each excerpt, and of the best excerpt of each linked page.
        excerpt_words: dict[int, float] = {}
        page_words: dict[int, float] = {}
        for position, score in self._keywords.scores(query).items():
            if position < len(self.passages):
                passage_words[position] = score
                continue
            excerpt = position - len(self.passages)
            excerpt_words[excerpt] = score
            number = self._excerpt_pages[excerpt]
            page_words[number] = max(score, page_words.get(number, 0.0))

        similarity = np.asarray(self._matrix @ target, np.float32)
        passage_similarity = similarity[: len(self.passages)]
        linked_similarity = similarity[len(self.passages) :]

        matches: list[Match] = []
        per_page: Counter[str] = Counter()
        seen: set[tuple[str, str]] = set()
        for number in _combine(_most_similar(passage_similarity), _best(passage_words)):
            passage = self.passages[number]
            score = float(passage_similarity[number])
            if score < min_score or (passage.url, passage.text) in seen:
                continue
            seen.add((passage.url, passage.text))
            per_page[passage.url] += 1
            if per_page[passage.url] <= _MAX_PER_PAGE:
                matches.append(Match(passage, score))
            if len(matches) == limit:
                break

        # A linked page that reaches either score is close to the best passage.
        close_similarity = float(passage_similarity.max(initial=0.0)) - _CLOSE_MARGIN
        close_words = max(passage_words.values(), default=0.0)
        linked: list[LinkedMatch] = []
        ranking = _combine(_most_similar(linked_similarity), _best(page_words))
        for number in ranking[:limit]:
            score = float(linked_similarity[number])
            if score < min_score:
                continue
            words = page_words.get(number, 0.0)
            is_close = score >= close_similarity or words >= close_words > 0
            excerpts = self._excerpts_of(number, excerpt_words)
            linked.append(LinkedMatch(self.linked[number], score, is_close, excerpts))
        return SearchResult(matches, linked)

    def _excerpts_of(
        self, number: int, words: dict[int, float]
    ) -> list[tuple[int, str]]:
        """Return the excerpts of a page that match the query's keywords, best first.

        If none match, return the first excerpt.
        """
        text, spans = self.linked[number].text, self._spans[number]
        first = self._first_excerpts[number]
        scores = {n: words.get(first + n, 0.0) for n in range(len(spans))}
        order = sorted(filter(scores.get, scores), key=lambda n: -scores[n])
        return [(n, text[slice(*spans[n])]) for n in order or range(len(spans[:1]))]


def _best(scores: dict[int, float]) -> list[int]:
    """Return the items with the highest scores, best first."""
    return heapq.nlargest(_COMBINED_CANDIDATES, scores, key=lambda n: scores[n])


def _most_similar(similarity: _Vector) -> list[int]:
    """Return the positions of the highest similarities, best first."""
    return np.argsort(-similarity, kind="stable")[:_COMBINED_CANDIDATES].tolist()


async def _pause(seconds: float) -> None:
    """Wait between embedding requests."""
    await asyncio.sleep(seconds)


async def _wait(seconds: float) -> None:
    """Wait until the next refresh."""
    await asyncio.sleep(seconds)


class PageIndex:
    """In-memory index of passages and their embeddings."""

    def __init__(self) -> None:
        self._contents = _Contents()
        # Vectors by passage key. Vectors from an interrupted refresh are kept,
        # so that the next attempt continues where it stopped.
        self._vectors: dict[str, _Vector] = {}
        # Completion time of the last full crawl. An interrupted crawl does not update it, so the next start begins a new crawl.
        self._crawled_at: datetime | None = None

    @property
    def _passages(self) -> list[Passage]:
        return self._contents.passages

    @property
    def _linked(self) -> list[Passage]:
        return self._contents.linked

    @property
    def ready(self) -> bool:
        """Return whether the index can be searched."""
        return bool(self._passages)

    @property
    def read_at(self) -> datetime | None:
        """Return when the guide or the listed pages were last fetched."""
        return max((passage.read_at for passage in self._passages), default=None)

    def status(self) -> dict[str, Any]:
        """Describe the index for the health endpoint."""
        return {
            "ready": self.ready,
            "passages": len(self._passages),
            "linked_pages": len(self._linked),
            "read_at": self.read_at.isoformat() if self.read_at else None,
        }

    def replace(
        self,
        passages: Iterable[Passage],
        vectors: dict[str, _Vector],
        linked: Iterable[Passage] = (),
    ) -> None:
        """Replace the contents of the index.

        Building the full index takes about a second, so call this in a thread while
        the service is running.
        """
        contents = _Contents(passages, vectors, linked)
        self._contents, self._vectors = contents, contents.vectors

    async def search(
        self,
        query: str,
        *,
        limit: int,
        min_score: float,
        timeout: float,
    ) -> SearchResult:
        """Return the passages and linked pages that best match a query.

        Every result has a similarity of at least `min_score`. Passages with the same
        text and different topics count once.
        """
        if not self.ready:
            return SearchResult([], [])
        [target] = await _embed([query], timeout)
        return await asyncio.to_thread(
            self._contents.search,
            query,
            target,
            limit=limit,
            min_score=min_score,
        )

    def page_text(self, url: str) -> str:
        """Return the passages of a page as one text, or an empty string."""
        key = address_key(url)
        parts = (
            f"## {p.heading}\n{p.text}" if p.heading else p.text
            for p in self._passages
            if address_key(p.url) == key
        )
        return "\n\n".join(dict.fromkeys(parts))

    def links_to(self, url: str) -> bool:
        """Return whether a URL is a linked page or appears in a passage."""
        return address_key(url) in self._contents.link_keys

    def _lacks_guide(self) -> bool:
        """Check whether the index is missing the student guide.

        The guide is expected only if an MCP server is configured.
        """
        return get_connection() is not None and not any(
            passage.url.startswith(_GUIDE_URL) for passage in self._passages
        )

    def _differs_from_list(self) -> bool:
        """Check whether the indexed URLs differ from those in pages.json."""
        indexed = {
            passage.url
            for passage in self._passages
            if not passage.url.startswith(_GUIDE_URL)
        }
        return indexed != {entry["url"] for entry in _official_entries()}

    async def refresh(self, *, guide_only: bool = False) -> None:
        """Fetch the pages, embed the changed passages, and persist the index.

        With `guide_only`, the official pages keep their current passages. Otherwise,
        the linked pages are also crawled if they are due for a refresh.
        """
        guide = await _read_guide_pages()
        official = _Fetched([], set()) if guide_only else await _read_official_pages()
        pages = _without_boilerplate(official.pages) + guide.pages
        if not pages:
            raise RuntimeError("no page could be read")
        passages = _passages_of(pages, datetime.now(UTC))
        read = {page.url for page in pages}
        for passage in self._passages:
            source = guide if passage.url.startswith(_GUIDE_URL) else official
            if passage.url not in read and source.may_have(passage):
                passages.append(passage)

        added = await self._embed_missing(passages)
        await asyncio.to_thread(self.replace, passages, self._vectors, self._linked)
        logger.info(
            "indexed %d passages from %d pages, %d of them new",
            len(self._passages),
            len(pages),
            added,
        )
        await self._save()
        if not guide_only and self._linked_pages_are_stale():
            await self._refresh_linked_pages(
                [link for page in official.pages for link in page.links]
            )

    def _linked_pages_are_stale(self) -> bool:
        """Check whether the last full crawl is missing or due for a refresh."""
        due = datetime.now(UTC) - _LINKED_REFRESH_INTERVAL
        return self._crawled_at is None or self._crawled_at <= due

    async def _refresh_linked_pages(self, links: list[str]) -> None:
        """Crawl linked pages, then index and persist them in stages.

        A full crawl takes about half an hour, and stages make its first pages
        searchable early. `links` are the URLs on the listed pages, including those in
        navigation menus.
        """
        links += [url for p in self._passages for _, url in _LINK_RE.findall(p.text)]
        found: dict[str, Passage] = {}
        stages = find_linked_pages([p.url for p in self._passages], links)
        # Stop the crawl if a stage cannot be saved.
        async with contextlib.aclosing(stages):
            async for pages in stages:
                read_at = datetime.now(UTC)
                for url, page in pages.items():
                    found[url] = _linked_passage(url, page, read_at)
                oldest = read_at - _UNREADABLE_PAGE_LIFETIME
                earlier = [p for p in self._linked if p.url not in found]
                linked = [*found.values(), *(p for p in earlier if p.read_at > oldest)]
                # Saving rewrites the whole index, so skip a stage that changes nothing.
                if not pages and len(linked) == len(self._linked):
                    continue
                added = await self._embed_missing(linked)
                await asyncio.to_thread(
                    self.replace, self._passages, self._vectors, linked
                )
                logger.info(
                    "indexed %d linked pages, %d of them new", len(linked), added
                )
                await self._save()
        self._crawled_at = datetime.now(UTC)
        await self._save_crawl_time()

    async def _embed_missing(self, passages: list[Passage]) -> int:
        """Embed the passages without a stored vector, and return their number."""
        missing = [p for p in passages if p.key not in self._vectors]
        speed = _RELAY_BYTES_PER_SECOND
        refused = start = 0
        while batch := missing[start : start + _BATCH_SIZE]:
            texts = [p.search_text for p in batch]
            try:
                vectors = await _embed(texts, _EMBED_TIMEOUT_SECONDS)
            except httpx.HTTPStatusError as exc:
                refused += 1
                if (
                    exc.response.status_code != httpx.codes.TOO_MANY_REQUESTS
                    or refused > _MAX_REFUSED_REQUESTS
                ):
                    raise
                speed *= _RATE_LIMIT_SLOWDOWN
                await _pause(_RATE_LIMIT_WAIT_SECONDS)
                continue
            self._vectors |= {p.key: v for p, v in zip(batch, vectors, strict=True)}
            start += _BATCH_SIZE
            if get_settings().openai_base_url:
                await _pause(sum(len(text.encode()) for text in texts) / speed)
        return len(missing)

    async def _save(self) -> None:
        """Replace the persisted index, if a database is configured."""
        pool = database_pool()
        if pool is None:
            return
        async with pool.connection() as conn:
            for table, passages in (
                ("campus_passages", self._passages),
                ("campus_linked_pages", self._linked),
            ):
                name = sql.Identifier("agent_memory", table)
                # Save each table in its own transaction, so that a linked page that cannot be stored does not roll back the listed pages.
                async with conn.transaction(), conn.cursor() as cursor:
                    await cursor.execute(sql.SQL("DELETE FROM {}").format(name))
                    await cursor.executemany(
                        sql.SQL(
                            "INSERT INTO {} "
                            "(key, url, title, heading, body, read_at, topic, "
                            "embedding) "
                            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::real[]) "
                            "ON CONFLICT (key) DO NOTHING"
                        ).format(name),
                        # Convert one vector at a time to limit memory use.
                        (
                            (
                                *(p.key, p.url, p.title, p.heading, p.text),
                                *(p.read_at, p.topic, self._vectors[p.key].tolist()),
                            )
                            for p in passages
                        ),
                    )

    async def _save_crawl_time(self) -> None:
        """Persist the time of the last full crawl, if a database is configured."""
        pool = database_pool()
        if pool is None:
            return
        async with pool.connection() as conn, conn.transaction():
            await conn.execute("DELETE FROM agent_memory.campus_crawl")
            if self._crawled_at:
                await conn.execute(
                    "INSERT INTO agent_memory.campus_crawl (finished_at) VALUES (%s)",
                    (self._crawled_at,),
                )

    async def load(self) -> None:
        """Load the persisted index, if there is one."""
        pool = database_pool()
        if pool is None:
            return
        vectors: dict[str, _Vector] = {}

        async def read(conn: AsyncConnection[Any], table: str) -> list[Passage]:
            passages: list[Passage] = []
            # Read a few rows at a time. A vector takes eight times as much memory before conversion, and Python would keep most of that memory.
            async with conn.cursor("campus_pages", binary=True) as cursor:
                name = sql.Identifier("agent_memory", table)
                await cursor.execute(sql.SQL("SELECT * FROM {}").format(name))
                while rows := await cursor.fetchmany(_ROWS_PER_READ):
                    for row in rows:
                        # Skip vectors of another size from an earlier version.
                        if len(row["embedding"]) != _EMBED_DIMS:
                            continue
                        passage = Passage(
                            row["url"],
                            row["title"],
                            row["heading"],
                            row["body"],
                            row["read_at"],
                            row["topic"],
                        )
                        # Recompute the key in case the way it is built has changed.
                        vectors[passage.key] = np.array(row["embedding"], np.float32)
                        passages.append(passage)
            return passages

        async with pool.connection() as conn, conn.transaction():
            passages = await read(conn, "campus_passages")
            linked = await read(conn, "campus_linked_pages")
            cursor = await conn.execute("SELECT * FROM agent_memory.campus_crawl")
            crawl = await cursor.fetchone()
        self._crawled_at = crawl["finished_at"] if crawl else None
        await asyncio.to_thread(self.replace, passages, vectors, linked)

    def _time_to_refresh(self) -> timedelta:
        """Return the time until the next scheduled refresh."""
        if self.read_at is None:
            return timedelta()
        return self.read_at + REFRESH_INTERVAL - datetime.now(UTC)

    async def keep_current(self) -> None:
        """Load the persisted index, then refresh it once a day.

        The index refreshes at startup if pages.json has changed since it was saved, or
        if the last full crawl is missing or older than a week.

        The guide comes from the MCP server, which can be down while the official
        pages are available. A missing guide is therefore retried on its own.
        """
        try:
            await self.load()
        except Exception:
            logger.warning("cannot load the saved page index", exc_info=True)
        # Check this only at startup. A listed page that cannot be fetched would otherwise cause constant refreshes.
        is_outdated = self._differs_from_list() or self._linked_pages_are_stale()
        while True:
            stale = is_outdated or self._time_to_refresh() <= timedelta()
            if stale or self._lacks_guide():
                try:
                    await self.refresh(guide_only=not stale)
                    is_outdated = False
                except Exception:
                    logger.warning("cannot refresh the page index", exc_info=True)
            delay = self._time_to_refresh()
            if is_outdated or delay <= timedelta() or self._lacks_guide():
                delay = _RETRY_DELAY
            await _wait(delay.total_seconds())


_index = PageIndex()
_task: asyncio.Task[None] | None = None


def page_index() -> PageIndex:
    """Return the shared index."""
    return _index


def start_indexing() -> None:
    """Start background indexing if it is enabled.

    Embeddings require OPENAI_API_KEY. Without the index, questions about campus
    life use the guide tools of the MCP server.
    """
    global _task
    settings = get_settings()
    if settings.index_pages and settings.openai_api_key and _task is None:
        _task = asyncio.create_task(_index.keep_current())


async def stop_indexing() -> None:
    """Stop the background indexing task."""
    global _task
    task, _task = _task, None
    if task is not None:
        task.cancel()
        await asyncio.wait([task])
