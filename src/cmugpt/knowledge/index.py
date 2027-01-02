"""Searchable index of the student guide and official CMU pages.

The index is small enough to keep in memory. It is persisted in PostgreSQL so pages
do not need to be fetched and embedded again after a restart. Passages are stored
separately from user memory, because thousands of them in the same vector index could
crowd out a user's own facts.

The index refreshes once a day. A page that cannot be fetched keeps its earlier
passages for a while, because its site may be down. A page that was deleted or is no
longer listed is removed.

Searches combine the two rankings. Embeddings find text with the same meaning, and
keywords find details such as names and room numbers.
"""

import asyncio
import hashlib
import heapq
import json
import logging
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np
import numpy.typing as npt

from .. import openai_api
from ..mcp_client import get_connection
from ..memory.store import database_pool
from ..settings import get_settings
from .extract import (
    Section,
    parse_calendar,
    parse_html,
    parse_markdown,
    to_passages,
)
from .keywords import KeywordIndex
from .links import address_key
from .live import USER_AGENT

logger = logging.getLogger(__name__)

# Embedding settings.
# The vectors are shorter than those of user memory to keep in-memory search fast.
# They are accurate enough for an index of this size.
_EMBED_MODEL = "text-embedding-3-large"
_EMBED_DIMS = 1024
_EMBED_TIMEOUT_SECONDS = 30.0
_BATCH_SIZE = 32
# Speed at which text is sent through the relay, in bytes per second.
# It is 80% of the relay's limit, which leaves room for the searches of users.
_RELAY_BYTES_PER_SECOND = 8_700
# After a refused request, wait until the rate limit has room again, then continue more slowly.
_RATE_LIMIT_WAIT_SECONDS = 60.0
_RATE_LIMIT_SLOWDOWN = 0.75
_MAX_REFUSED_REQUESTS = 10

# Time between refreshes, and the retry delay after a failed refresh.
REFRESH_INTERVAL = timedelta(days=1)
_RETRY_DELAY = timedelta(minutes=15)

_FETCH_TIMEOUT_SECONDS = 20.0
_MAX_CONCURRENT_FETCHES = 4
# Larger responses are skipped. The largest page in the list is about 150 KB.
_MAX_PAGE_BYTES = 3 * 1024 * 1024

# Treat text repeated across this many pages as site navigation or footer content.
_BOILERPLATE_PAGES = 5

# Maximum number of passages from one page in a search result.
_MAX_PER_PAGE = 3

_GUIDE_URL = "https://cmu.guide"

# A page is removed if it could not be fetched for this long.
_UNREADABLE_PAGE_LIFETIME = timedelta(days=14)

# Results that each ranking contributes to the combined one, and the constant that limits how much the first places count. 60 is the usual value.
_COMBINED_CANDIDATES = 60
_RANK_OFFSET = 60

_LINK_RE = re.compile(r"\[([^\[\]]*)\]\((https?://[^)\s]+)\)")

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
        content = "\n".join((self.url, self.title, self.heading, self.text, self.topic))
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
class _Page:
    """Fetched page content and source metadata."""

    url: str
    title: str
    sections: list[Section]
    max_passages: int | None = None


@dataclass(frozen=True)
class _Fetched:
    """The result of reading one source, which is the official pages or the guide.

    An earlier page that is in neither field was deleted or is no longer listed. If no
    page could be read, the whole source is treated as unavailable.
    """

    pages: list[_Page]
    # Addresses of listed pages that could not be read but may still exist.
    unavailable: set[str]

    def may_have(self, passage: Passage) -> bool:
        """Return whether the page of an earlier passage may still exist."""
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

    `source` is the address to fetch if it differs from the page to cite.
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
    return _Page(url, page.title, page.sections, entry.get("max_passages"))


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
        _Page(
            page.url,
            page.title,
            [
                replace(
                    section,
                    text="\n".join(
                        x for x in section.text.split("\n") if keep(page, x)
                    ),
                )
                for section in page.sections
            ],
            page.max_passages,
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


def _combine(*rankings: list[int]) -> list[int]:
    """Merge rankings so that an item near the top of several comes first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for place, item in enumerate(ranking[:_COMBINED_CANDIDATES]):
            scores[item] = scores.get(item, 0.0) + 1 / (_RANK_OFFSET + place)
    return sorted(scores, key=lambda item: scores[item], reverse=True)


class _Contents:
    """The searchable contents of the index.

    They are never changed after they are built, so a search can run in a thread
    while the index is refreshed.
    """

    def __init__(
        self,
        passages: Iterable[Passage] = (),
        vectors: dict[str, _Vector] | None = None,
    ) -> None:
        # Two pages can share a passage key only if they are the same page.
        unique = {passage.key: passage for passage in passages}
        self.passages = list(unique.values())
        # One row for each passage.
        self._matrix = np.array([(vectors or {})[key] for key in unique], np.float32)
        # The vectors are views of the rows, so that they are stored only once.
        self.vectors: dict[str, _Vector] = {
            key: self._matrix[row] for row, key in enumerate(unique)
        }
        self._keywords = KeywordIndex(
            f"{p.title}\n{p.heading}\n{p.topic or p.text}" for p in self.passages
        )
        self.link_keys = {
            address_key(url)
            for passage in self.passages
            for _, url in _LINK_RE.findall(passage.text)
        }

    def search(
        self, query: str, target: _Vector, *, limit: int, min_score: float
    ) -> list[Match]:
        """Search by the words and the embedding of a query."""
        similarity = np.asarray(self._matrix @ target, np.float32)
        words = self._keywords.scores(query)
        matches: list[Match] = []
        per_page: Counter[str] = Counter()
        seen: set[tuple[str, str]] = set()
        for number in _combine(_most_similar(similarity), _best(words)):
            passage = self.passages[number]
            score = float(similarity[number])
            if score < min_score or (passage.url, passage.text) in seen:
                continue
            seen.add((passage.url, passage.text))
            per_page[passage.url] += 1
            if per_page[passage.url] <= _MAX_PER_PAGE:
                matches.append(Match(passage, score))
            if len(matches) == limit:
                break
        return matches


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

    @property
    def _passages(self) -> list[Passage]:
        return self._contents.passages

    @property
    def ready(self) -> bool:
        """Return whether the index can be searched."""
        return bool(self._passages)

    @property
    def read_at(self) -> datetime | None:
        """Return when pages were last fetched."""
        return max((passage.read_at for passage in self._passages), default=None)

    def status(self) -> dict[str, Any]:
        """Describe the index for the health endpoint."""
        return {
            "ready": self.ready,
            "passages": len(self._passages),
            "read_at": self.read_at.isoformat() if self.read_at else None,
        }

    def replace(self, passages: Iterable[Passage], vectors: dict[str, _Vector]) -> None:
        """Replace the contents of the index.

        This takes a moment for the full index, so a running service calls it in a
        thread.
        """
        contents = _Contents(passages, vectors)
        self._contents, self._vectors = contents, contents.vectors

    async def search(
        self, query: str, *, limit: int, min_score: float, timeout: float
    ) -> list[Match]:
        """Return the passages that best match a query.

        Every result has at least the similarity `min_score`. Passages with the same
        text and different topics count once.
        """
        if not self.ready:
            return []
        [target] = await _embed([query], timeout)
        return await asyncio.to_thread(
            self._contents.search, query, target, limit=limit, min_score=min_score
        )

    def page_text(self, url: str) -> str:
        """Return the indexed text of a page, or an empty string."""
        key = address_key(url)
        parts = (
            f"## {p.heading}\n{p.text}" if p.heading else p.text
            for p in self._passages
            if address_key(p.url) == key
        )
        return "\n\n".join(dict.fromkeys(parts))

    def links_to(self, url: str) -> bool:
        """Return whether the address comes from an indexed page or its links."""
        return address_key(url) in self._contents.link_keys

    def _lacks_guide(self) -> bool:
        """Check whether the index is missing the student guide.

        The guide is expected only if an MCP server is configured.
        """
        return get_connection() is not None and not any(
            passage.url.startswith(_GUIDE_URL) for passage in self._passages
        )

    def _differs_from_list(self) -> bool:
        """Check whether the official pages in the index are those in pages.json."""
        indexed = {
            passage.url
            for passage in self._passages
            if not passage.url.startswith(_GUIDE_URL)
        }
        return indexed != {entry["url"] for entry in _official_entries()}

    async def refresh(self, *, guide_only: bool = False) -> None:
        """Fetch the pages, embed the changed passages, and persist the index.

        With `guide_only`, the official pages keep their current passages.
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
        await asyncio.to_thread(self.replace, passages, self._vectors)
        logger.info(
            "indexed %d passages from %d pages, %d of them new",
            len(self._passages),
            len(pages),
            added,
        )
        await self._save()

    async def _embed_missing(self, passages: list[Passage]) -> int:
        """Embed the passages that have no vector yet, and return their number."""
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
        rows = [
            (
                *(p.key, p.url, p.title, p.heading, p.text, p.read_at, p.topic),
                self._vectors[p.key].tolist(),
            )
            for p in self._passages
        ]
        async with pool.connection() as conn, conn.transaction():
            await conn.execute("DELETE FROM agent_memory.campus_passages")
            async with conn.cursor() as cursor:
                await cursor.executemany(
                    "INSERT INTO agent_memory.campus_passages "
                    "(key, url, title, heading, body, read_at, topic, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::real[]) "
                    "ON CONFLICT (key) DO NOTHING",
                    rows,
                )

    async def load(self) -> None:
        """Load the persisted index, if there is one."""
        pool = database_pool()
        if pool is None:
            return
        async with pool.connection() as conn:
            cursor = await conn.execute("SELECT * FROM agent_memory.campus_passages")
            rows = await cursor.fetchall()
        # Skip vectors of another size, which an earlier version may have stored.
        rows = [row for row in rows if len(row["embedding"]) == _EMBED_DIMS]
        passages = {
            row["key"]: Passage(
                row["url"],
                row["title"],
                row["heading"],
                row["body"],
                row["read_at"],
                row["topic"],
            )
            for row in rows
        }
        vectors = {row["key"]: np.array(row["embedding"], np.float32) for row in rows}
        # Recompute the keys in case the way they are built has changed.
        await asyncio.to_thread(
            self.replace,
            passages.values(),
            {p.key: vectors[key] for key, p in passages.items()},
        )

    def _time_to_refresh(self) -> timedelta:
        """Return the time until the next scheduled refresh."""
        if self.read_at is None:
            return timedelta()
        return self.read_at + REFRESH_INTERVAL - datetime.now(UTC)

    async def keep_current(self) -> None:
        """Load the persisted index, then refresh it once a day.

        If pages.json has changed since the index was saved, the index is refreshed at
        startup instead of at the next daily refresh.

        The guide comes from the MCP server, which can be down while the official
        pages are available. A missing guide is therefore retried on its own.
        """
        try:
            await self.load()
        except Exception:
            logger.warning("cannot load the saved page index", exc_info=True)
        # Check this only at startup.
        # A listed page that stays unreadable would otherwise cause constant refreshes.
        is_outdated = self._differs_from_list()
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
