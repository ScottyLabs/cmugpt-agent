"""Unit tests for the index of the student guide and the official CMU pages.

The pages and the embeddings are served over local HTTP. With DATABASE_URL set,
as in CI, persistence is tested against PostgreSQL.
"""

import asyncio
import tomllib
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psycopg
import pytest
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.routing import APIRoute

from cmugpt import memory, planning, relay
from cmugpt.knowledge import extract, index, tool
from cmugpt.knowledge.extract import Section, to_passages
from cmugpt.schema import UserInput
from cmugpt.settings import get_settings

Serve = Callable[[Any, int], AbstractAsyncContextManager[None]]

_WORDS = ("gym", "print", "park", "deadline")


def _vector(text: str) -> list[float]:
    """Embed a text by the topic words it contains."""
    values = [float(word in text.lower()) for word in _WORDS]
    length = sum(values) ** 0.5 or 1.0
    return [value / length for value in values] + [0.0] * (1024 - len(_WORDS))


class FakeCampus:
    """Serve pages and the embeddings endpoint, and count the embedded texts."""

    def __init__(self, port: int) -> None:
        self.url = f"http://127.0.0.1:{port}"
        self.pages = {
            "gym": "<h1>Gym</h1><p>The gym opens at 7.</p>",
            "print": "<h1>Printing</h1><p>You can print for free.</p>",
        }
        # Names of pages that return HTTP 503, as in an outage.
        self.failing: set[str] = set()
        self.embedded: list[str] = []
        # Error status codes to return for the next embedding requests.
        self.refusals: list[int] = []
        self.app = FastAPI()
        self.app.post("/v1/embeddings")(self._embed)
        self.app.get("/{name}")(self._page)

    async def _embed(self, request: Request) -> dict[str, Any]:
        if self.refusals:
            raise HTTPException(self.refusals.pop(0))
        texts = (await request.json())["input"]
        self.embedded += texts
        return {"data": [{"embedding": _vector(text)} for text in texts]}

    async def _page(self, name: str) -> Response:
        if name in self.failing:
            return Response(status_code=503)
        if name not in self.pages:
            return Response(status_code=404)
        return Response(self.pages[name], media_type="text/html")


@pytest.fixture
def campus(port: int, monkeypatch: pytest.MonkeyPatch) -> FakeCampus:
    """Point the index at two local pages and the local embeddings endpoint."""
    fake = FakeCampus(port)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("OPENAI_BASE_URL", f"{fake.url}/v1")
    monkeypatch.setattr(index, "_RELAY_BYTES_PER_SECOND", float("inf"))
    entries = [{"url": f"{fake.url}/gym"}, {"url": f"{fake.url}/print"}]
    monkeypatch.setattr(index, "_official_entries", lambda: entries)
    return fake


async def _find(pages: index.PageIndex, query: str) -> list[str]:
    result = await pages.search(query, limit=4, min_score=0.3, timeout=5)
    return [match.passage.text for match in result.passages]


async def test_search_finds_the_matching_page(
    campus: FakeCampus, serve: Serve, port: int
) -> None:
    pages = index.PageIndex()
    async with serve(campus.app, port):
        assert await _find(pages, "gym") == []
        await pages.refresh()
        assert await _find(pages, "when does the gym open") == ["The gym opens at 7."]
        assert await _find(pages, "tell me a joke") == []
    assert pages.page_text(f"{campus.url}/gym/") == "## Gym\nThe gym opens at 7."


async def test_refresh_embeds_only_what_changed_and_keeps_unreadable_pages(
    campus: FakeCampus, serve: Serve, port: int
) -> None:
    pages = index.PageIndex()
    async with serve(campus.app, port):
        await pages.refresh()
        campus.embedded.clear()
        campus.pages["gym"] = "<h1>Gym</h1><p>The gym opens at 9.</p>"
        campus.failing.add("print")
        await pages.refresh()
        assert len(campus.embedded) == 1
        assert await _find(pages, "gym") == ["The gym opens at 9."]
        assert await _find(pages, "print") == ["You can print for free."]


async def test_refused_request_is_sent_again_more_slowly(
    campus: FakeCampus, serve: Serve, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []

    async def pause(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(index, "_pause", pause)
    monkeypatch.setattr(index, "_RELAY_BYTES_PER_SECOND", 1)
    monkeypatch.setattr(index, "_BATCH_SIZE", 1)
    pages = index.PageIndex()
    async with serve(campus.app, port):
        campus.refusals = [429]
        await pages.refresh()
        assert await _find(pages, "gym") == ["The gym opens at 7."]
        assert await _find(pages, "print") == ["You can print for free."]
        # The pause after each request is proportional to the length of its text.
        refused, *pauses = waits
        lengths = sorted(len(text) for text in campus.embedded[:2])
        assert refused == index._RATE_LIMIT_WAIT_SECONDS
        assert sorted(pauses) == [
            length / index._RATE_LIMIT_SLOWDOWN for length in lengths
        ]
        # Other errors are not retried.
        campus.refusals = [500]
        campus.pages["gym"] = "<h1>Gym</h1><p>The gym opens at 9.</p>"
        with pytest.raises(httpx.HTTPStatusError):
            await pages.refresh()


def test_indexing_leaves_room_in_the_relay_limit() -> None:
    limit = relay._EMBEDDING_BYTES_PER_WINDOW / relay._RATE_WINDOW_SECONDS
    assert 0.8 * limit >= index._RELAY_BYTES_PER_SECOND


async def test_deleted_page_is_removed(
    campus: FakeCampus, serve: Serve, port: int
) -> None:
    pages = index.PageIndex()
    async with serve(campus.app, port):
        await pages.refresh()
        del campus.pages["print"]
        await pages.refresh()
        assert await _find(pages, "print") == []
        assert await _find(pages, "gym") == ["The gym opens at 7."]


async def test_page_that_stays_unreadable_is_removed(
    campus: FakeCampus, serve: Serve, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = index.PageIndex()
    async with serve(campus.app, port):
        await pages.refresh()
        campus.failing.add("print")
        monkeypatch.setattr(index, "_UNREADABLE_PAGE_LIFETIME", timedelta())
        await pages.refresh()
        assert await _find(pages, "print") == []


@pytest.mark.parametrize("deleted", [True, False])
async def test_outage_of_the_whole_site_removes_nothing(
    campus: FakeCampus,
    serve: Serve,
    port: int,
    monkeypatch: pytest.MonkeyPatch,
    deleted: bool,
) -> None:
    async def read_guide() -> index._Fetched:
        page = index._Page("https://cmu.guide/park/", "", [Section("", "Park")])
        return index._Fetched([page], set())

    pages = index.PageIndex()
    async with serve(campus.app, port):
        await pages.refresh()
        if deleted:
            campus.pages.clear()
        else:
            campus.failing |= set(campus.pages)
        monkeypatch.setattr(index, "_UNREADABLE_PAGE_LIFETIME", timedelta())
        monkeypatch.setattr(index, "_read_guide_pages", read_guide)
        await pages.refresh()
        assert await _find(pages, "gym") == ["The gym opens at 7."]
        assert await _find(pages, "print") == ["You can print for free."]
        assert await _find(pages, "park") == ["Park"]


async def test_page_taken_off_the_list_is_removed_at_startup(
    campus: FakeCampus, serve: Serve, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def wait(_seconds: float) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(index, "_wait", wait)
    gym, _ = index._official_entries()
    pages = index.PageIndex()
    async with serve(campus.app, port):
        await pages.refresh()
        # Remove a page from the list while the saved index is still current.
        now = datetime.now(UTC)
        linked = index.Passage("https://www.cmu.edu/pool/", "", "", "Pool", now)
        vectors = pages._vectors | {linked.key: np.array(_vector("pool"), np.float32)}
        pages.replace(pages._passages, vectors, [linked])
        monkeypatch.setattr(index, "_official_entries", lambda: [gym])
        with pytest.raises(asyncio.CancelledError):
            await pages.keep_current()
        assert await _find(pages, "print") == []
        assert await _find(pages, "gym") == ["The gym opens at 7."]


async def test_deleted_guide_page_is_removed_unless_the_guide_is_down(
    campus: FakeCampus, serve: Serve, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    def page(name: str) -> index._Page:
        url = f"https://cmu.guide/{name}/"
        return index._Page(url, "", [Section("", f"{name} guide")])

    guide = index._Fetched([page("park"), page("deadline")], set())

    async def read_guide() -> index._Fetched:
        return guide

    monkeypatch.setattr(index, "_read_guide_pages", read_guide)
    pages = index.PageIndex()
    async with serve(campus.app, port):
        await pages.refresh()
        guide = index._Fetched([], set())
        await pages.refresh()
        assert await _find(pages, "deadline") == ["deadline guide"]
        guide = index._Fetched([page("park")], set())
        await pages.refresh(guide_only=True)
        assert await _find(pages, "deadline") == []
        assert await _find(pages, "park") == ["park guide"]
        assert await _find(pages, "gym") == ["The gym opens at 7."]


async def test_missing_guide_is_retried_without_the_official_pages(
    campus: FakeCampus, serve: Serve, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    guide: list[index._Page] = []
    official_reads = 0
    read_official = index._read_official_pages

    async def read_guide() -> index._Fetched:
        return index._Fetched(guide, set())

    async def count_official() -> index._Fetched:
        nonlocal official_reads
        official_reads += 1
        return await read_official()

    waits: list[float] = []

    async def wait(seconds: float) -> None:
        waits.append(seconds)
        # The MCP server recovers during the first wait.
        guide[:] = [index._Page("https://cmu.guide/park/", "", [Section("", "Park")])]
        if len(waits) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(index, "get_connection", object)
    monkeypatch.setattr(index, "_read_guide_pages", read_guide)
    monkeypatch.setattr(index, "_read_official_pages", count_official)
    monkeypatch.setattr(index, "_RELAY_BYTES_PER_SECOND", float("inf"))
    pages = index.PageIndex()
    async with serve(campus.app, port):
        monkeypatch.setattr(index, "_wait", wait)
        with pytest.raises(asyncio.CancelledError):
            await pages.keep_current()
        assert await _find(pages, "park") == ["Park"]
        assert await _find(pages, "gym") == ["The gym opens at 7."]
    assert official_reads == 1
    assert waits[0] == index._RETRY_DELAY.total_seconds() < waits[1]


async def test_new_pages_are_read_at_startup(
    campus: FakeCampus, serve: Serve, port: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    gym, printing = index._official_entries()
    unreadable = {"url": f"{campus.url}/missing"}
    waits: list[float] = []

    async def wait(seconds: float) -> None:
        waits.append(seconds)
        raise asyncio.CancelledError

    monkeypatch.setattr(index, "_wait", wait)
    pages = index.PageIndex()
    async with serve(campus.app, port):
        monkeypatch.setattr(index, "_official_entries", lambda: [gym])
        await pages.refresh()
        # Add two pages to the list while the index is still current.
        entries = [gym, printing, unreadable]
        monkeypatch.setattr(index, "_official_entries", lambda: entries)
        with pytest.raises(asyncio.CancelledError):
            await pages.keep_current()
        assert await _find(pages, "print") == ["You can print for free."]
    # The unreadable page is not retried until the next daily refresh.
    assert waits[0] > index._RETRY_DELAY.total_seconds()


async def test_saved_copy_is_loaded_after_a_restart(
    campus: FakeCampus, serve: Serve, port: int
) -> None:
    if not get_settings().database_url:
        pytest.skip("needs PostgreSQL")
    async with serve(campus.app, port):
        await memory.setup_store()
        # Restore the developer's original index, because tests can use their database.
        saved = index.PageIndex()
        await saved.load()
        try:
            # PostgreSQL rejects NUL characters, which a few pages contain.
            campus.pages["gym"] = "<h1>Gym</h1><p>The gym\0 opens at 7.</p>"
            pages = index.PageIndex()
            await pages.refresh()
            pool = index.Passage(
                "https://www.cmu.edu/pool/", "Pool", "", "Swim", datetime.now(UTC)
            )
            vectors = pages._vectors | {pool.key: np.array(_vector("pool"), np.float32)}
            pages.replace(pages._passages, vectors, [pool])
            await pages._save()
            campus.embedded.clear()
            restarted = index.PageIndex()
            await restarted.load()
            assert restarted.ready and campus.embedded == []
            assert await _find(restarted, "gym") == ["The gym opens at 7."]
            assert restarted._linked == [pool]
            assert restarted._crawled_at == pages._crawled_at is not None

            # A linked page that cannot be stored does not roll back the listed pages.
            gym = [p for p in pages._passages if "gym" in p.text]
            broken = replace(pool, text="\0")
            vectors = pages._vectors | {broken.key: pages._vectors[pool.key]}
            pages.replace(gym, vectors, [broken])
            with pytest.raises(psycopg.DataError):
                await pages._save()
            await restarted.load()
            assert restarted._passages == gym
            assert restarted._linked == [pool]
        finally:
            await saved._save()
            await saved._save_crawl_time()
            await memory.close_store()


async def test_passages_reach_the_model_and_count_when_cited(
    campus: FakeCampus, serve: Serve, port: int
) -> None:
    async with serve(campus.app, port):
        await index.page_index().refresh()
        plan = await planning.plan_turn(UserInput(query=""), None)
        names = {tool.name for tool in plan.tools}
        assert tool.SEARCH_PAGES_TOOL_NAME in names and plan.pages

        pages = tool.PageLookup("gym")
        context = await planning.build_turn_context(None, None, "gym", pages=pages)
        assert "The gym opens at 7." in context.text
        assert f"{campus.url}/gym" in context.page_urls

        off = await planning.plan_turn(UserInput(query=""), ["guide"])
        assert off.pages is None
        assert tool.SEARCH_PAGES_TOOL_NAME not in {tool.name for tool in off.tools}


@pytest.mark.parametrize(("enabled", "started"), [("1", True), ("0", False)])
async def test_index_can_be_turned_off(
    monkeypatch: pytest.MonkeyPatch, enabled: str, started: bool
) -> None:
    async def keep_current(_: index.PageIndex) -> None:
        return None

    monkeypatch.setattr(index.PageIndex, "keep_current", keep_current)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("INDEX_PAGES", enabled)
    index.start_indexing()
    assert (index._task is not None) is started
    await index.stop_indexing()


def test_only_previews_turn_the_index_off() -> None:
    profiles = tomllib.loads(Path("secretspec.toml").read_text())["profiles"]
    off = [name for name, entries in profiles.items() if "INDEX_PAGES" in entries]
    assert off == ["preview"]
    assert profiles["preview"]["INDEX_PAGES"]["default"] == "0"


async def test_answer_continues_when_the_search_fails(campus: FakeCampus) -> None:
    passage = index.Passage("https://a.test", "A", "", "text", datetime.now(UTC))
    index.page_index().replace([passage], {passage.key: np.ones(1, np.float32)})
    # Nothing is listening on the port of the embeddings endpoint.
    assert await tool.PageLookup("gym").prefetch() == ("", [])


def test_html_keeps_links_and_drops_menus() -> None:
    html = """
      <title>Housing</title>
      <nav><ul><li><a href="/dining/#hours">Menu</a><li>More</ul></nav>
      <h2>Repairs</h2><p>Use the <a href="/portal">portal</a>.</p>
      <footer>Contact</footer>"""
    title, sections, links = extract.parse_html(html, "https://cmu.test/housing/")
    assert title == "Housing"
    assert to_passages(sections) == [
        Section("Repairs", "Use the [portal](https://cmu.test/portal).")
    ]
    # Links in navigation menus are extracted even though their text is not.
    assert links == ["https://cmu.test/dining/", "https://cmu.test/portal"]


def test_table_stays_in_one_passage_with_its_header() -> None:
    def week(day: int) -> str:
        rows = "".join(
            f"<tr><td>Library {n}</td><td>open until {n} pm</td></tr>"
            for n in range(30)
        )
        return f"<table><tr><th>Jan {day}</th></tr>{rows}</table>"

    _, sections, _ = extract.parse_html(
        f"<h1>Hours</h1>{week(4)}{week(11)}", "https://a.test"
    )
    first, second = to_passages(sections)
    assert first.text.startswith("Jan 4") and "Library 29" in first.text
    assert second.text.startswith("Jan 11") and "Jan 4" not in second.text


def _event(day: str, name: str) -> str:
    return (
        f"BEGIN:VEVENT\r\nDTSTART;VALUE=DATE:{day}\r\nSUMMARY:{name}\r\nEND:VEVENT\r\n"
    )


def test_calendar_lists_the_dates_of_each_semester() -> None:
    days = [_event(f"2027030{n}", "Spring Break\\; No\r\n  Classes") for n in (7, 8, 9)]
    calendar = "".join(
        [
            _event("20270622", "Drop Deadline"),
            _event("20270301", "Drop Deadline"),
            *days,
        ]
    )
    sections = extract.parse_calendar(calendar)
    assert {section.text for section in sections} == {
        "Spring 2027 semester\n"
        "- Mon, Mar 1, 2027: Drop Deadline\n"
        "- Sun, Mar 7, 2027 to Tue, Mar 9, 2027: Spring Break; No Classes\n"
        "\n"
        "Summer 2027 semester\n"
        "- Tue, Jun 22, 2027: Drop Deadline"
    }
    assert sections[0].topic == "Spring 2027: Mon, Mar 1, 2027: Drop Deadline"


async def test_a_date_question_finds_the_whole_calendar_once(
    campus: FakeCampus, serve: Serve, port: int
) -> None:
    events = [
        _event(f"202703{day}", f"Deadline {'x' * 80}") for day in range(10, 30, 2)
    ]

    async def calendar() -> Response:
        return Response("".join(events), media_type="text/calendar")

    # The catch-all route of the fixture would answer first.
    campus.app.router.routes.insert(0, APIRoute("/print", calendar))
    pages = index.PageIndex()
    async with serve(campus.app, port):
        await pages.refresh()
        [found] = await _find(pages, "which deadline is next")
    assert found.count("Deadline") == len(events)
    assert pages.page_text(f"{campus.url}/print") == found


def test_text_is_split_at_line_breaks() -> None:
    text = f"  First line.\nSecond line.\n\n{'x' * 45}\nLast"
    parts = ["First line.", "Second line.", "x" * 20, "x" * 20, "xxxxx\nLast"]
    assert extract.split_text(text, 20) == parts
    assert [text[a:b] for a, b in extract.split_spans(text, 20)] == parts
    assert extract.split_text(" \n ", 20) == []


def test_repeated_lines_are_removed() -> None:
    pages = [
        index._Page(f"https://a.test/{n}", "", [Section("", f"Footer\nFact {n}")])
        for n in range(index._BOILERPLATE_PAGES)
    ]
    cleaned = index._without_boilerplate(pages)
    assert [page.sections[0].text for page in cleaned] == [
        f"Fact {n}" for n in range(index._BOILERPLATE_PAGES)
    ]
    # Text repeated on fewer pages may be a shared fact, so it is kept.
    assert index._without_boilerplate(pages[1:]) == pages[1:]


def test_every_listed_page_has_an_https_address() -> None:
    entries = index._official_entries()
    urls = [entry["url"] for entry in entries]
    assert len(urls) == len(set(urls)) > 50
    assert all(
        entry.get("source", entry["url"]).startswith("https://") for entry in entries
    )
