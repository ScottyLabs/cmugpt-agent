"""Unit tests for live page reads, the crawler, and the search of linked pages.

DNS lookups and HTTP responses are faked, so nothing here reaches the network.
"""

import asyncio
import json
import socket
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from cmugpt.knowledge import extract, index, links, live, tool
from cmugpt.knowledge.extract import Section
from cmugpt.knowledge.index import Passage
from cmugpt.knowledge.keywords import KeywordIndex
from cmugpt.knowledge.live import PageReadError, read_page

_PAGE = "https://www.cmu.edu/gym/"
_PUBLIC_ADDRESS = "128.2.42.52"


class FakeWeb:
    """Serve fake responses by URL, and record the requests."""

    def __init__(self) -> None:
        self.pages: dict[str, httpx.Response] = {}
        # IP addresses by hostname. Other hosts resolve to a public address, so that only URL validation can stop a request to them.
        self.addresses: dict[str, list[str]] = {}
        self.requests: list[httpx.Request] = []
        self.delay = 0.0

    def add(self, url: str, body: str, **headers: str) -> None:
        """Serve an HTML page."""
        self.pages[url] = httpx.Response(
            200, text=body, headers={"content-type": "text/html", **headers}
        )

    def redirect(self, url: str, target: str) -> None:
        """Redirect one URL to another."""
        self.pages[url] = httpx.Response(302, headers={"location": target})

    def look_up(self, host: str, port: int, *_: Any, **__: Any) -> list[Any]:
        """Stand in for socket.getaddrinfo."""
        addresses = self.addresses.get(host, [_PUBLIC_ADDRESS])
        if not addresses:
            raise socket.gaierror
        kind = (socket.AF_INET, socket.SOCK_STREAM, 6, "")
        return [(*kind, (address, port)) for address in addresses]

    async def respond(self, request: httpx.Request) -> httpx.Response:
        """Return the response for one request."""
        self.requests.append(request)
        await asyncio.sleep(self.delay)
        url = f"{request.url.scheme}://{request.headers['host']}{request.url.path}"
        response = self.pages.get(url, httpx.Response(404))
        if not response.is_stream_consumed:
            return response
        # Stream the body, as a real server does.
        return httpx.Response(
            response.status_code,
            headers=response.headers,
            stream=httpx.ByteStream(response.content),
        )


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> FakeWeb:
    """Replace DNS lookups and HTTP requests."""
    fake = FakeWeb()
    monkeypatch.setattr(socket, "getaddrinfo", fake.look_up)
    monkeypatch.setattr(
        live,
        "_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(fake.respond)),
    )
    return fake


def _index_page(text: str, vector: index._Vector | None = None) -> None:
    """Put one page in the shared index."""
    url = "https://www.cmu.edu/indexed/"
    passage = Passage(url, "Indexed", "", text, datetime.now(UTC))
    index.page_index().replace(
        [passage], {passage.key: np.ones(1, np.float32) if vector is None else vector}
    )


def _reader(message: str = "") -> Callable[..., Any]:
    """Return the function behind guide_read_page for one user message."""
    return tool._PageReader(message).read


@pytest.mark.parametrize(
    "url",
    [
        "ftp://www.cmu.edu/",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://example.com/",
        "https://cmu.edu.example.com/",
        "https://notcmu.edu/",
        "https://www.cmu.edu./",
        "https://example.com\\@www.cmu.edu/",
        "https://user:secret@www.cmu.edu/",
        "https://@www.cmu.edu/",
        "https://www.cmu.edu:8443/",
        "https://www.cmu.edu:port/",
        "https://127.0.0.1/",
        "https://[::1]/",
        "https://login.cmu.edu/idp/",
        "",
    ],
)
async def test_other_addresses_are_refused(web: FakeWeb, url: str) -> None:
    with pytest.raises(PageReadError):
        await read_page(url)
    assert web.requests == []


@pytest.mark.parametrize(
    "addresses",
    [
        # The hostname does not resolve.
        [],
        ["127.0.0.1"],
        ["10.0.0.5"],
        ["169.254.169.254"],
        ["100.64.0.1"],
        # A single non-public address is enough to reject the host.
        [_PUBLIC_ADDRESS, "192.168.1.1"],
    ],
)
async def test_hosts_without_a_public_address_are_refused(
    web: FakeWeb, addresses: list[str]
) -> None:
    web.addresses["internal.cmu.edu"] = addresses
    web.redirect(_PAGE, "https://internal.cmu.edu/")
    for url in ("https://internal.cmu.edu/", _PAGE):
        with pytest.raises(PageReadError, match="could not be reached"):
            await read_page(url)
    # Only the redirecting page was requested.
    assert [request.headers["host"] for request in web.requests] == ["www.cmu.edu"]


async def test_request_goes_to_the_checked_address_over_https(web: FakeWeb) -> None:
    web.add(_PAGE, "<title>Gym</title><h1>Gym</h1><p>It opens at 7.</p>")
    page = await read_page("http://www.cmu.edu/gym/#hours")
    assert page.url == _PAGE
    assert page.sections[-1].text == "It opens at 7."
    [request] = web.requests
    assert (request.url.scheme, request.url.host) == ("https", _PUBLIC_ADDRESS)
    # The certificate is verified against the hostname instead of the IP address.
    assert request.extensions["sni_hostname"] == "www.cmu.edu"


async def test_redirects_are_followed_within_cmu(web: FakeWeb) -> None:
    web.redirect("https://www.cmu.edu/old", "/gym/")
    web.add(_PAGE, "<p>It opens at 7.</p>")
    assert (await read_page("https://www.cmu.edu/old")).url == _PAGE


@pytest.mark.parametrize(
    "target",
    [
        "https://example.com/",
        "https://127.0.0.1/",
        "https://www.cmu.edu:8443/",
        "https://login.cmu.edu/idp/",
        "file:///etc/passwd",
    ],
)
async def test_each_redirect_is_checked(web: FakeWeb, target: str) -> None:
    web.redirect("https://www.cmu.edu/a", "/b")
    web.redirect("https://www.cmu.edu/b", target)
    with pytest.raises(PageReadError):
        await read_page("https://www.cmu.edu/a")
    assert len(web.requests) == 2


async def test_endless_redirects_stop(web: FakeWeb) -> None:
    web.redirect(_PAGE, _PAGE)
    with pytest.raises(PageReadError, match="redirect limit"):
        await read_page(_PAGE)
    assert len(web.requests) == live._MAX_REDIRECTS + 1


async def test_large_page_is_abandoned_at_the_limit(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live, "_MAX_BYTES", 1_000)
    sent = 0

    async def endless() -> AsyncIterator[bytes]:
        nonlocal sent
        while True:
            sent += 100
            yield b"x" * 100

    web.pages[_PAGE] = httpx.Response(
        200, content=endless(), headers={"content-type": "text/html"}
    )
    with pytest.raises(PageReadError, match="too large"):
        await read_page(_PAGE)
    assert sent == 1_100


async def test_slow_page_is_abandoned(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live, "_TIMEOUT_SECONDS", 0.05)
    web.delay = 5.0
    started = time.perf_counter()
    with pytest.raises(PageReadError, match="could not be reached"):
        await read_page(_PAGE)
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(404), "does not exist"),
        (httpx.Response(403), "does not allow access"),
        (httpx.Response(500), "HTTP 500"),
        (httpx.Response(200, content=b"%PDF"), "unsupported file type"),
        (httpx.Response(200, json={}), "unsupported file type"),
        (httpx.Response(200, html="<p></p>"), "no readable text"),
        (
            httpx.Response(200, html='<p>Sign in</p><input type="password">'),
            "requires a login",
        ),
        (
            httpx.Response(
                200,
                stream=httpx.ByteStream(b"compressed"),
                headers={"content-type": "text/html", "content-encoding": "gzip"},
            ),
            "unsupported content encoding",
        ),
    ],
)
async def test_unreadable_page_gives_the_reason(
    web: FakeWeb, response: httpx.Response, reason: str
) -> None:
    web.pages[_PAGE] = response
    with pytest.raises(PageReadError, match=reason):
        await read_page(_PAGE)


async def test_plain_text_is_read(web: FakeWeb) -> None:
    web.pages[_PAGE] = httpx.Response(200, text="It opens at 7.")
    assert (await read_page(_PAGE)).sections[0].text == "It opens at 7."


@pytest.mark.parametrize("charset", ["idna", "hex", "undefined", "punycode", "unknown"])
async def test_unusable_encodings_are_ignored(web: FakeWeb, charset: str) -> None:
    web.pages[_PAGE] = httpx.Response(
        200,
        content=b"<p>It opens at 7.</p>",
        headers={"content-type": f"text/html; charset={charset}"},
    )
    assert "It opens at 7." in (await read_page(_PAGE)).sections[0].text


async def test_invalid_host_names_are_refused() -> None:
    for name in ("a" * 64, ".".join(["a" * 60] * 5)):
        with pytest.raises(PageReadError):
            await read_page(f"https://{name}.cmu.edu/")


async def test_nul_characters_are_removed(web: FakeWeb) -> None:
    # PostgreSQL cannot store NUL characters.
    web.pages[_PAGE] = httpx.Response(200, text="It opens\0 at 7.")
    assert (await read_page(_PAGE)).sections[0].text == "It opens at 7."
    web.add(_PAGE, "<title>G\0ym</title><h1>Ho\0urs</h1><p>It opens\0 at 7.</p>")
    page = await read_page(_PAGE)
    assert page.title == "Gym"
    assert Section("Hours", "It opens at 7.") in page.sections


async def test_indexed_page_is_not_opened(web: FakeWeb) -> None:
    _index_page("The gym opens at 7.")
    assert await _reader()("https://cmu.edu/indexed/index.html") == (
        "The gym opens at 7."
    )
    assert web.requests == []


async def test_only_addresses_from_a_page_or_the_user_are_opened(web: FakeWeb) -> None:
    _index_page(f"See the [gym]({_PAGE}).")
    other = "https://www.cmu.edu/pool/"
    web.add(_PAGE, f'<p>Also see the <a href="{other}">pool</a>.</p>')
    web.add(other, "<p>The pool opens at 9.</p>")

    read = _reader()
    with pytest.raises(PageReadError, match="did not come from"):
        await read(other)
    with pytest.raises(PageReadError, match="did not come from"):
        await read(f"{_PAGE}?note=a-private-fact")
    assert web.requests == []
    # A page that was read can lead to the next one within the same turn.
    assert "(read just now)" in await read(_PAGE)
    assert "The pool opens at 9." in await read(other)

    with pytest.raises(PageReadError, match="did not come from"):
        await _reader()(other)
    assert "opens at 9" in await _reader(f"What does {other} say?")(other)


@pytest.mark.parametrize(
    "message",
    [
        "What does cmu.edu/gym say?",
        "I read www.cmu.edu/gym.",
        f"Is this right ({_PAGE})?",
    ],
)
async def test_address_typed_by_the_user_is_opened(web: FakeWeb, message: str) -> None:
    web.add(_PAGE, "<p>It opens at 7.</p>")
    assert "It opens at 7." in await _reader(message)(_PAGE)


async def test_one_answer_opens_a_few_pages(web: FakeWeb) -> None:
    urls = [f"https://www.cmu.edu/{i}" for i in range(tool._MAX_LIVE_PAGES + 1)]
    for url in urls:
        web.add(url, "<p>It opens at 7.</p>")
    read = _reader(" ".join(urls))
    for url in urls[:-1]:
        await read(url)
    with pytest.raises(PageReadError, match="No more pages"):
        await read(urls[-1])
    assert len(web.requests) == tool._MAX_LIVE_PAGES


async def test_long_page_returns_the_parts_that_match(web: FakeWeb) -> None:
    filler = "".join(f"<p>Paragraph {i}. {'Other text. ' * 20}</p>" for i in range(200))
    web.add(_PAGE, f"{filler}<p>The massage fee is $30.</p>{filler}")
    text = await _reader(_PAGE)(_PAGE, "What is the massage fee?")
    assert "The massage fee is $30." in text
    assert "This page is long" in text
    assert len(text) < 12_000


def _embed_by_word(monkeypatch: pytest.MonkeyPatch, *words: str) -> list[str]:
    """Embed each text by the words it contains, and record the embedded texts."""
    embedded: list[str] = []

    async def embed(texts: list[str], _timeout: float) -> list[index._Vector]:
        embedded.extend(texts)
        return [
            np.array([word in text.lower() for word in words], np.float32)
            for text in texts
        ]

    monkeypatch.setattr(index, "_embed", embed)
    return embedded


async def _refresh_links(text: str, *menu_links: str) -> index.PageIndex:
    """Index one page with the given text, and crawl the pages it links to."""
    [vector] = await index._embed([text], 1)
    _index_page(text, vector)
    pages = index.page_index()
    await pages._refresh_linked_pages(list(menu_links))
    return pages


async def test_linked_pages_are_read_two_links_deep(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedded = _embed_by_word(monkeypatch, "massage", "pool")
    root = "https://www.cmu.edu"
    web.add(f"{root}/a", f'<h1>Massage</h1><p>Book it <a href="{root}/b">here</a>.</p>')
    web.add(
        f"{root}/b",
        f'<nav><a href="{root}/c">More</a></nav><h1>Pool</h1><p>Swim.</p>',
    )
    web.add(f"{root}/c", "<p>Three links away.</p>")
    web.add(f"{root}/menu", "<p>Linked only from a menu.</p>")
    web.redirect(f"{root}/old", "/a")
    web.redirect(f"{root}/self", "/indexed/")
    web.add(f"{root}/indexed/", "<p>Already in the index.</p>")
    pages = await _refresh_links(
        f"[A]({root}/a) [old]({root}/old) [self]({root}/self) [gone]({root}/gone) "
        f"[file]({root}/a.pdf) [draft](https://cms-staging.andrew.cmu.edu/a) "
        "[shop](https://example.com/a)",
        f"{root}/menu",
    )
    urls = {page.url for page in pages._linked}
    assert urls == {f"{root}/a", f"{root}/b", f"{root}/menu"}
    assert "\nMassage\nBook it here." in embedded
    hosts = {request.headers["host"] for request in web.requests}
    assert hosts == {"www.cmu.edu"}
    assert not any(request.url.path.endswith(".pdf") for request in web.requests)
    # The model can read a page two links away without reading the first one.
    assert "Swim." in await _reader()(f"{root}/b")


async def test_linked_pages_survive_an_outage_for_a_while(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    _embed_by_word(monkeypatch, "gym")
    web.add(_PAGE, "<p>The gym opens at 7.</p>")
    pages = await _refresh_links(f"[Gym]({_PAGE})")
    assert not pages._linked_pages_are_stale()
    web.pages.clear()
    await pages._refresh_linked_pages([])
    assert [page.url for page in pages._linked] == [_PAGE]
    monkeypatch.setattr(index, "_UNREADABLE_PAGE_LIFETIME", timedelta())
    await pages._refresh_linked_pages([])
    assert pages._linked == []


async def test_crawling_rules_of_a_site_are_followed(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    _embed_by_word(monkeypatch, "gym")
    root = "https://guides.cmu.edu"
    web.pages[f"{root}/robots.txt"] = httpx.Response(
        200, text="User-agent: *\nCrawl-delay: 10\n  Disallow: /search?\n"
    )
    for name in ("a", "b", "search"):
        web.add(f"{root}/{name}", "<p>A guide.</p>")
    waits: list[float] = []

    async def wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(links, "_wait", wait)
    pages = await _refresh_links(f"[a]({root}/a) [b]({root}/b) [s]({root}/search?q=x)")
    assert [page.url for page in pages._linked] == [f"{root}/a", f"{root}/b"]
    assert "/search" not in {request.url.path for request in web.requests}
    assert waits == [10.0, 10.0]

    # The delay limits the number of pages from a slow host, but not from other hosts.
    monkeypatch.setattr(links, "_MAX_SITE_DELAY_SECONDS", 10)
    allowed, _ = await links._allowed_pages([f"{root}/a", f"{root}/b", _PAGE])
    assert allowed == [f"{root}/a", _PAGE]


async def test_slow_sites_do_not_hold_up_the_other_pages(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    _embed_by_word(monkeypatch, "gym")
    slow = "https://guides.cmu.edu"
    web.pages[f"{slow}/robots.txt"] = httpx.Response(
        200, text="User-agent: *\nCrawl-delay: 10\n"
    )
    web.add(f"{slow}/a", f'<p>A guide with a <a href="{slow}/b">second part</a>.</p>')
    web.add(f"{slow}/b", "<p>The second part.</p>")
    web.add(_PAGE, f'<p>The <a href="{_PAGE}pool">pool</a>.</p>')
    web.add(f"{_PAGE}pool", "<p>It opens at 7.</p>")
    pages = index.page_index()

    others_are_saved = asyncio.Event()

    async def stop(_seconds: float) -> None:
        await others_are_saved.wait()
        raise asyncio.CancelledError

    saved: list[list[str]] = []

    async def save() -> None:
        saved.append([page.url for page in pages._linked])
        if len(saved) == 2:
            others_are_saved.set()

    monkeypatch.setattr(links, "_wait", stop)
    monkeypatch.setattr(pages, "_save", save)
    monkeypatch.setattr(pages, "_crawled_at", None)
    with pytest.raises(asyncio.CancelledError):
        await _refresh_links(f"[a]({slow}/a) [Gym]({_PAGE})")
    # An interrupted crawl keeps its saved stages, and the next start crawls again.
    assert saved == [[_PAGE], [_PAGE, f"{_PAGE}pool"]]
    assert pages._linked_pages_are_stale()

    async def wait(_seconds: float) -> None:
        # Pages from the interrupted crawl stay in the index during the next one.
        assert f"{_PAGE}pool" in {page.url for page in pages._linked}

    monkeypatch.setattr(links, "_wait", wait)
    await pages._refresh_linked_pages([])
    urls = {page.url for page in pages._linked}
    assert urls == {_PAGE, f"{_PAGE}pool", f"{slow}/a", f"{slow}/b"}
    assert not pages._linked_pages_are_stale()


async def test_pages_for_students_are_read_first(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(links, "_MAX_LINKED_PAGES", 3)
    root = "https://www.cmu.edu"
    found = [
        f"{root}/{path}"
        for path in (
            "math/seminars",
            "hub/news/2026/",
            "math/about/faculty/",
            "hr/benefits/",
            "hub/forms.html",
            "math/courses",
            "hub/tuition.html",
        )
    ]
    indexed = [f"{root}/hub/", f"{root}/hub/calendar/"]
    async for _ in links.find_linked_pages(indexed, found):
        pass
    assert _paths(web) == [
        "/hub/forms.html",
        "/hub/tuition.html",
        "/math/seminars",
    ]


async def test_excerpt_is_shown_only_if_it_may_be_better(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    _embed_by_word(monkeypatch, "massage", "shuttle")
    web.add(_PAGE, "<title>Massage</title><p>Massage costs $30.</p>")
    await _refresh_links(f"The shuttle leaves at 9. [More]({_PAGE})")

    block, urls = await tool.PageLookup("How much is a massage?").prefetch()
    assert "Massage costs $30." in block and _PAGE in urls
    block, _ = await tool.PageLookup("When does the shuttle leave?").prefetch()
    assert "leaves at 9" in block and "other CMU pages" not in block
    # Stop words do not count as a keyword match.
    vector = np.array([0.5, 1.0], np.float32)
    found = index.page_index()._contents.search(
        "What is this?", vector, limit=4, min_score=0.3
    )
    assert found.passages and not any(match.is_close for match in found.linked)
    assert "Massage costs $30." in await tool.PageLookup("").search("massage price")


def _fill_index(
    monkeypatch: pytest.MonkeyPatch,
    listed: dict[str, float],
    linked: dict[str, tuple[float, str]],
) -> None:
    """Index pages by name with a fixed similarity to every query."""

    def vector(similarity: float) -> index._Vector:
        return np.array([similarity, (1 - similarity**2) ** 0.5], np.float32)

    async def embed(texts: list[str], _timeout: float) -> list[index._Vector]:
        return [vector(1.0) for _ in texts]

    def page(name: str, text: str) -> Passage:
        url = f"https://www.cmu.edu/{name}"
        return Passage(url, name, "", text, datetime.now(UTC))

    monkeypatch.setattr(index, "_embed", embed)
    passages = {page(name, f"About {name}."): score for name, score in listed.items()}
    others = {page(name, text): score for name, (score, text) in linked.items()}
    vectors = {p.key: vector(score) for p, score in (passages | others).items()}
    index.page_index().replace(passages, vectors, others)


def _long_page(*numbers: int) -> str:
    """Return a page with nine parts, where the given parts mention parking."""
    return "\n".join(
        f"Part {n}. " + ("Parking permit. " if n in numbers else "") + "word " * 180
        for n in range(9)
    )


async def test_source_that_matches_better_gets_more_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listed = {"p1": 0.6, "p2": 0.55, "p3": 0.5, "p4": 0.45}
    linked = {
        "best": (0.7, _long_page(1, 4, 7, 8)),
        "next": (0.65, _long_page(2, 3)),
        "last": (0.64, "No other words."),
    }
    _fill_index(monkeypatch, listed, linked)
    block, _ = await tool.PageLookup("parking permit").prefetch()
    assert "About p1." in block and "About p2." not in block
    # Three excerpts of the best page fit, and they keep their order on the page.
    best, following, last = block.split("Page: ")[2:]
    parts = [line.split(".")[0] for line in best.split("\n") if "Part " in line]
    assert parts == ["Part 1", "Part 4", "Part 7"] and best.count("[...]") == 2
    assert "Part 2." in following and "Part 3." not in following
    assert "No other words." in last

    _fill_index(monkeypatch, listed | {"p1": 0.67}, linked)
    block, _ = await tool.PageLookup("parking permit").prefetch()
    assert "About p2." in block and "About p3." not in block
    assert block.count("Part ") == 4 and "/last" in block

    _fill_index(monkeypatch, listed | {"p1": 0.72}, linked)
    block, _ = await tool.PageLookup("parking permit").prefetch()
    assert "About p3." in block and "About p4." not in block
    assert block.count("Part ") == 3 and "/next" in block and "/last" not in block

    _fill_index(monkeypatch, {"p1": 0.9, "p2": 0.8}, {"far": (0.6, "No such words.")})
    block, _ = await tool.PageLookup("parking permit").prefetch()
    assert "About p2." in block and "/far" not in block


async def test_later_search_returns_text_that_was_not_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    linked = {"best": (0.7, _long_page(0, 1, 2, 3, 4))}
    _fill_index(monkeypatch, {"p1": 0.6, "p2": 0.5}, linked)
    pages = tool.PageLookup("parking permit")
    block, _ = await pages.prefetch()
    assert "About p1." in block and "Part 2." in block and "Part 3." not in block
    result = await pages.search("parking permit")
    assert "About p2." in result and "About p1." not in result
    assert "Part 3." in result and "Part 2." not in result
    assert (await pages.search("parking permit")).startswith("No additional results")

    # A new turn with the same question starts without any shown content.
    assert (await tool.PageLookup("parking permit").prefetch())[0] == block


async def test_keywords_find_a_detail_deep_in_a_page(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Give every text the same embedding, so that only keywords affect the ranking.
    _embed_by_word(monkeypatch, "")
    filler = f"<p>{'Other text about the building. ' * 20}</p>" * 20
    for name in ("dining", "parking"):
        web.add(f"https://www.cmu.edu/{name}", f"<title>{name}</title>{filler}")
    web.add(
        "https://www.cmu.edu/printing",
        f"<title>Printing</title>{filler}<h2>Porter Hall</h2><p>Room A7</p>{filler}",
    )
    await _refresh_links(
        "[a](https://www.cmu.edu/dining) [b](https://www.cmu.edu/parking) "
        "[c](https://www.cmu.edu/printing) The gym opens at 7."
    )
    result = await index.page_index().search(
        "Where is the printer in Porter Hall?", limit=1, min_score=0.3, timeout=1
    )
    [match] = result.linked
    assert match.page.url == "https://www.cmu.edu/printing"
    [_, excerpt], *_ = match.excerpts
    assert "Room A7" in excerpt and len(excerpt) <= index._EXCERPT_CHARS


def test_keyword_scores() -> None:
    texts = ["Printers in Porter Hall", "The printer", "Dining hours", ""]
    scores = KeywordIndex(texts).scores("Where is the PRINTER in Porter Hall at CMU?")
    # A text that matches more words scores higher, and words with other endings match.
    assert set(scores) == {0, 1} and scores[0] > scores[1]
    assert KeywordIndex(texts).scores("what is the") == {}
    assert KeywordIndex([]).scores("printer") == {}


async def test_one_page_cannot_stop_a_crawl(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    _embed_by_word(monkeypatch, "gym")
    web.add(_PAGE, "<p>The gym opens at 7.</p>")
    read = links.read_page

    async def read_page(url: str) -> live.LivePage:
        if url.endswith("/broken"):
            raise RuntimeError
        return await read(url)

    monkeypatch.setattr(links, "read_page", read_page)
    long_name = f"https://{'a' * 64}.cmu.edu/"
    pages = await _refresh_links(
        f"[a](https://www.cmu.edu/broken) [b]({long_name}) [Gym]({_PAGE})"
    )
    assert [page.url for page in pages._linked] == [_PAGE]


async def test_crawl_saves_one_stage_at_a_time(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    _embed_by_word(monkeypatch, "gym")
    slow = "https://guides.cmu.edu"
    web.pages[f"{slow}/robots.txt"] = httpx.Response(
        200, text="User-agent: *\nCrawl-delay: 10\n"
    )
    for root in (slow, "https://www.cmu.edu"):
        web.add(f"{root}/a", f'<p>Part 1 at {root}. <a href="{root}/b">Next</a></p>')
        web.add(f"{root}/b", f"<p>Part 2 at {root}.</p>")
    pages = index.page_index()
    active = saves = 0

    async def save() -> None:
        nonlocal active, saves
        active += 1
        assert active == 1
        # Give the other hosts time to finish their next stage during the save.
        await asyncio.sleep(0.01)
        active -= 1
        saves += 1

    async def wait(_seconds: float) -> None:
        await asyncio.sleep(0)

    monkeypatch.setattr(links, "_wait", wait)
    monkeypatch.setattr(pages, "_save", save)
    await _refresh_links(f"[a]({slow}/a) [b](https://www.cmu.edu/a)")
    assert len(pages._linked) == saves == 4


async def test_failed_save_stops_the_crawl(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    _embed_by_word(monkeypatch, "gym")
    slow = "https://guides.cmu.edu"
    web.pages[f"{slow}/robots.txt"] = httpx.Response(
        200, text="User-agent: *\nCrawl-delay: 10\n"
    )
    web.add(f"{slow}/a", "<p>A guide.</p>")
    web.add(_PAGE, "<p>The gym opens at 7.</p>")

    async def save() -> None:
        raise OSError

    monkeypatch.setattr(index.page_index(), "_save", save)
    with pytest.raises(OSError):
        await _refresh_links(f"[a]({slow}/a) [Gym]({_PAGE})")
    assert asyncio.all_tasks() == {asyncio.current_task()}


def _paths(web: FakeWeb) -> list[str]:
    """Return the paths of the requested pages in order."""
    paths = [request.url.path for request in web.requests]
    return [path for path in paths if path != "/robots.txt"]


async def test_departments_have_their_own_limit(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(links, "_MAX_LINKED_PAGES", 1)
    monkeypatch.setattr(links, "_MAX_DEPARTMENT_PAGES", 3)
    root = "https://www.cmu.edu"
    monkeypatch.setattr(links, "_DEPARTMENTS", {"Science": [f"{root}/bio/"]})
    names = ("about", "research/", "15-151", "minor", "apply", "degrees/bs")
    menu = "".join(f'<a href="{root}/bio/{name}">x</a>' for name in names)
    web.add(f"{root}/bio/", f"<nav>{menu}</nav><p>Biology.</p>")
    for name in names:
        web.add(f"{root}/bio/{name}", f"<p>About {name}.</p>")
    web.add(f"{root}/hub/forms", "<p>Forms.</p>")
    found = [f"{root}/bio/about", f"{root}/hub/forms"]
    stages = [s async for s in links.find_linked_pages([f"{root}/hub/"], found)]
    # The department URL does not count toward the limit of the general crawl.
    assert _paths(web) == ["/hub/forms", "/bio/", "/bio/minor", "/bio/apply"]
    assert sum(len(stage) for stage in stages) == 4


async def test_other_department_pages_use_the_remaining_room(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = "https://design.cmu.edu"
    monkeypatch.setattr(links, "_MAX_DEPARTMENT_PAGES", 4)
    monkeypatch.setattr(links, "_DEPARTMENTS", {"Arts": [root]})
    names = ("about", "events/", "51-101-course", "minor", "history")
    menu = "".join(f'<a href="{root}/{name}">x</a>' for name in names)
    web.add(root + "/", f"<nav>{menu}</nav><p>Design.</p>")
    for name in names:
        web.add(f"{root}/{name}", f"<p>About {name}.</p>")
    web.add(f"{root}/minor", f'<p>The <a href="{root}/degrees">degrees</a>.</p>')
    async for _ in links.find_linked_pages([], []):
        pass
    # The broken link to /degrees does not count, so one more page is fetched.
    assert _paths(web) == ["/", "/minor", "/degrees", "/about", "/51-101-course"]


async def test_general_program_pages_come_before_research(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = "https://www.cmu.edu/math"
    monkeypatch.setattr(links, "_DEPARTMENTS", {"Science": [f"{root}/"]})
    sites = links._Departments()
    names = ("student/awards", "student/a/b/c", "about", "student/a", "minor")
    sites.set_aside(f"{root}/{name}" for name in names)
    chosen = sites.next_pages(sites.home_pages, links._DEPARTMENT_DEPTH - 1)
    paths = [url.removeprefix(f"{root}/") for url in chosen]
    assert paths == ["minor", "student/a", "student/a/b/c", "about", "student/awards"]


async def test_slow_department_keeps_its_limit(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = "https://www.cs.cmu.edu"
    monkeypatch.setattr(links, "_MAX_DEPARTMENT_PAGES", 3)
    monkeypatch.setattr(links, "_DEPARTMENTS", {"CS": [f"{root}/"]})
    web.pages[f"{root}/robots.txt"] = httpx.Response(
        200, text="User-agent: *\nCrawl-delay: 10\n"
    )
    menu = "".join(f'<a href="{root}/degree{n}">x</a>' for n in range(9))
    web.add(f"{root}/", f"<nav>{menu}</nav><p>Computer science.</p>")
    for number in range(9):
        web.add(f"{root}/degree{number}", "<p>A degree.</p>")
    waits: list[float] = []

    async def wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(links, "_wait", wait)
    # A link from a listed page does not take the place of a program page.
    async for _ in links.find_linked_pages([], [f"{root}/partnerships"]):
        pass
    assert _paths(web) == ["/", "/degree0", "/degree1"]
    assert waits == [10.0] * 3


async def test_delay_of_a_host_found_late_is_followed(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The department also uses its hostname without "www".
    root, alias = "https://www.cs.cmu.edu", "https://cs.cmu.edu"
    monkeypatch.setattr(links, "_DEPARTMENTS", {"CS": [f"{root}/"]})
    for host in (root, alias):
        web.pages[f"{host}/robots.txt"] = httpx.Response(
            200, text="User-agent: *\nCrawl-delay: 10\n"
        )
    web.add(f"{root}/", f'<p>A <a href="{alias}/degree">degree</a>.</p>')
    web.add(f"{alias}/degree", "<p>The degree.</p>")
    waits: list[float] = []

    async def wait(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(links, "_wait", wait)
    async for _ in links.find_linked_pages([], []):
        pass
    assert _paths(web) == ["/", "/degree"]
    assert waits == [10.0] * 2


async def test_department_pages_found_late_are_read(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    slow, quick = "https://www.cs.cmu.edu", "https://www.ri.cmu.edu"
    monkeypatch.setattr(links, "_DEPARTMENTS", {"CS": [f"{slow}/", f"{quick}/"]})
    web.pages[f"{slow}/robots.txt"] = httpx.Response(
        200, text="User-agent: *\nCrawl-delay: 10\n"
    )
    # The slow host links to the other department from its last crawl level.
    monkeypatch.setattr(links, "_DEPARTMENT_DEPTH", 2)
    web.add(f"{slow}/", f'<p>Our <a href="{slow}/degrees">degrees</a>.</p>')
    web.add(f"{slow}/degrees", f'<p>A <a href="{quick}/masters">master\'s</a>.</p>')
    web.add(f"{quick}/", "<p>Robotics.</p>")
    web.add(f"{quick}/masters", "<p>The master's in robotics.</p>")
    others_are_read = asyncio.Event()

    async def wait(_seconds: float) -> None:
        await others_are_read.wait()

    monkeypatch.setattr(links, "_wait", wait)
    found: list[str] = []
    empty = 0
    async for pages in links.find_linked_pages([], []):
        found += pages
        # The remaining stages of the other host are empty.
        empty += not pages
        if empty == links._LINK_DEPTH + links._DEPARTMENT_DEPTH - 1:
            others_are_read.set()
    assert found == [f"{quick}/", f"{slow}/", f"{slow}/degrees", f"{quick}/masters"]


async def test_pages_further_away_are_read_in_sections_for_students(
    web: FakeWeb, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = "https://www.cmu.edu"
    monkeypatch.setattr(links, "_DEPARTMENTS", {"Science": [f"{root}/math/"]})
    monkeypatch.setattr(links, "_MAX_LINKED_PAGES", 1)
    monkeypatch.setattr(links, "_MAX_OTHER_PAGES", 1)
    names = ("hub/menu", "hub/billing", "hub/tuition", "giving-day/about")
    menu = "".join(f'<a href="{root}/{name}">x</a>' for name in names)
    web.add(f"{root}/math/", f"<nav>{menu}</nav><p>Math.</p>")
    for name in names:
        web.add(f"{root}/{name}", f"<p>About {name}.</p>")
    indexed = [f"{root}/hub/"]
    async for _ in links.find_linked_pages(indexed, [f"{root}/hub/menu"]):
        pass
    # The final pass has its own limit and fetches pages only from listed sections.
    assert _paths(web) == ["/hub/menu", "/math/", "/hub/billing"]


def test_pages_belong_to_the_closest_department() -> None:
    departments = ("cmu.edu/dietrich", "cmu.edu/dietrich/english")
    root = "https://www.cmu.edu"
    for path, department in (
        ("/dietrich/english/minor.html", "cmu.edu/dietrich/english"),
        ("/dietrich/english-minor.html", "cmu.edu/dietrich"),
        ("/dietrich/?a=1", "cmu.edu/dietrich"),
        ("/hub/", None),
    ):
        assert links._department_of(root + path, departments) == department


def test_listed_departments_and_offices_are_usable() -> None:
    folder = Path(links.__file__).parent
    departments = json.loads((folder / "departments.json").read_text("utf-8"))
    offices = json.loads((folder / "offices.json").read_text("utf-8"))
    urls = [url for school in departments.values() for url in school] + offices
    keys = {links.address_key(url) for url in urls}
    assert len(urls) == len(keys)
    # If the crawler excluded a homepage, it would miss the whole website.
    assert links._new_pages(urls, set(), keys) == urls


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/hub/contact/staff.html", True),
        ("/oie/about/staff.html", True),
        ("/computing/start/faculty-staff.html", False),
        ("/about-us/staff/", False),
        ("/hr/benefits/", False),
        ("/physics/people/", False),
        # "bio" and "people" are part of the homepage URLs here.
        ("/bio/undergraduate/", True),
        ("/bio/people/", False),
        ("/library/people/a-librarian", True),
        # Anyone with a CMU account can publish a personal page.
        ("/~professor/advising", False),
        ("/%7Eprofessor/advising", False),
    ],
)
def test_only_pages_for_students_are_followed(path: str, expected: bool) -> None:
    sites = ("cmu.edu/bio", "cmu.edu/library/people")
    url = f"https://www.cmu.edu{path}"
    assert links._new_pages([url], set(), sites) == [url] * expected


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.andrew.cmu.edu/user/someone/", False),
        ("https://www.andrew.cmu.edu/user/", False),
        ("https://www.andrew.cmu.edu//user/someone/", False),
        ("https://www.andrew.cmu.edu/%75ser/someone/", False),
        ("https://www.andrew.cmu.edu/a/../user/someone/", False),
        ("https://www.cs.cmu.edu/afs/cs/user/someone/", False),
        # These pages explain how to use AFS.
        ("https://www.cmu.edu/computing/services/afs/", True),
    ],
)
def test_personal_pages_are_excluded_however_the_url_is_written(
    url: str, expected: bool
) -> None:
    assert links._new_pages([url], set()) == [url] * expected


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/math/research/", False),
        ("/math/undergraduate/research-opportunities", True),
        ("/math/current-students/awards.html", True),
        ("/math/awards/", False),
        ("/math/undergraduate/events/", False),
        # The research filter skips offices, because their job pages are for students.
        ("/career/jobs", True),
    ],
)
def test_research_is_left_out_unless_it_is_for_students(
    monkeypatch: pytest.MonkeyPatch, path: str, expected: bool
) -> None:
    root = "https://www.cmu.edu"
    monkeypatch.setattr(links, "_DEPARTMENTS", {"Science": [f"{root}/math/"]})
    monkeypatch.setattr(links, "_OFFICES", [f"{root}/career/"])
    sites = links._Departments()
    assert sites.set_aside([root + path]) == []
    last = links._DEPARTMENT_DEPTH - 1
    assert sites.next_pages(sites.home_pages, last) == [root + path] * expected


def test_index_php_does_not_change_an_address() -> None:
    addresses = ("/mhci", "/index.php/mhci", "/index%2ephp/mhci", "/index%2Ephp/mhci/")
    keys = {links.address_key(f"https://www.hcii.cmu.edu{a}") for a in addresses}
    assert keys == {"hcii.cmu.edu/mhci"}


def test_host_case_does_not_change_an_address() -> None:
    assert links.address_key("https://WWW.CMU.edu/Gym") == "cmu.edu/Gym"


def test_only_a_whole_file_name_is_removed_from_an_address() -> None:
    root = "https://www.cmu.edu/a"
    assert links.address_key(f"{root}/index.html") == "cmu.edu/a"
    assert links.address_key(f"{root}/reindex.html") == "cmu.edu/a/reindex.html"


def test_encoded_spaces_do_not_change_an_address() -> None:
    url = "https://www.cmu.edu/fso/uk awards/"
    assert links.address_key(url.replace(" ", "%20")) == links.address_key(url)
    # Other encoded characters are kept, so that only known URLs can be read.
    assert links.address_key("https://www.cmu.edu/%61") == "cmu.edu/%61"


@pytest.mark.parametrize("delay", ["\u00b2", "9" * 400, "9" * 5_000])
async def test_site_with_malformed_rules_is_skipped(web: FakeWeb, delay: str) -> None:
    robots = f"User-agent: *\nCrawl-delay: {delay}\n"
    web.pages["https://guides.cmu.edu/robots.txt"] = httpx.Response(200, text=robots)
    allowed, _ = await links._allowed_pages(["https://guides.cmu.edu/a", _PAGE])
    assert allowed == [_PAGE]


async def test_crawling_rules_are_read_a_few_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = most = 0

    async def read_page(_url: str) -> live.LivePage:
        nonlocal active, most
        active += 1
        most = max(most, active)
        await asyncio.sleep(0)
        active -= 1
        raise PageReadError("This page does not exist.")

    monkeypatch.setattr(links, "read_page", read_page)
    monkeypatch.setattr(links, "_MAX_SITES", 20)
    urls = [f"https://site{number}.cmu.edu/" for number in range(30)]
    allowed, _ = await links._allowed_pages(urls)
    assert allowed == urls[:20]
    assert most == links._MAX_CONCURRENT_FETCHES


def test_brackets_in_an_address_do_not_break_the_link() -> None:
    html = '<p><a href="/search?a[]=1">Search</a></p>'
    page = extract.parse_html(html, "https://www.cmu.edu/")
    address = "https://www.cmu.edu/search?a%5B%5D=1"
    assert page.links == [address]
    assert index._LINK_RE.findall(page.sections[0].text) == [("Search", address)]


async def test_slow_encoding_is_not_used(web: FakeWeb) -> None:
    web.pages[_PAGE] = httpx.Response(
        200,
        content=b"abc-" + b"a9" * 500_000,
        headers={"content-type": "text/plain; charset=punycode"},
    )
    started = time.perf_counter()
    await read_page(_PAGE)
    assert time.perf_counter() - started < 2.0


async def test_redirect_to_a_personal_page_is_not_indexed(web: FakeWeb) -> None:
    web.redirect(_PAGE, "https://www.cs.cmu.edu/~someone/")
    web.add("https://www.cs.cmu.edu/~someone/", "<p>A personal page.</p>")
    assert [s async for s in links.find_linked_pages([], [_PAGE]) if s] == []


def test_repeated_words_in_an_address_are_checked_quickly() -> None:
    start = time.perf_counter()
    assert links._new_pages([f"{_PAGE}{'news' * 20_000}!"], set())
    assert time.perf_counter() - start < 1
    # The parser ignores URLs that are too long.
    page = extract.parse_html(f'<a href="/{"a" * 3_000}">A</a>', _PAGE)
    assert page.links == [] and page.sections[0].text == "A"


def test_many_small_pieces_are_parsed_quickly() -> None:
    start = time.perf_counter()
    page = extract.parse_html("<h1>Gym</h1>" + "<b>a</b> " * 150_000, _PAGE)
    assert len(page.sections[1].text) == 2 * 150_000 - 1
    assert time.perf_counter() - start < 5


@pytest.mark.parametrize(
    "html",
    [
        # Each table repeats the heading above it.
        f"<h1>{'Gym ' * 100_000}</h1>{'<table>x' * 100_000}",
        f"<h1>{'a<table>' * 100_000}",
        "<h1>Gym</h1>" * 50_000,
        "x</h1>" * 200_000,
    ],
    ids=["tables", "tables-in-heading", "headings", "end-tags"],
)
def test_many_sections_are_parsed_quickly(html: str) -> None:
    start = time.perf_counter()
    page = extract.parse_html(html, _PAGE)
    assert time.perf_counter() - start < 5
    assert sum(len(s.heading) + len(s.text) for s in page.sections) < 5_000_000


def test_long_title_is_shortened() -> None:
    # The title is part of every prompt and embedding request that uses the page.
    page = extract.parse_html(f"<title>{'Gym ' * 10_000}</title>", _PAGE)
    assert page.title.startswith("Gym Gym") and len(page.title) <= 300


def test_text_after_the_last_allowed_section_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(extract, "_MAX_SECTIONS", 2)
    html = "<h1>Gym</h1><p>Open.</p><h2>Pool</h2><p>Closed.</p><table><td>7</table>"
    page = extract.parse_html(html, _PAGE)
    assert page.sections[-1] == Section("Gym", "Open.\nPool\nClosed.\n7")


def test_broken_links_are_parsed_quickly() -> None:
    started = time.perf_counter()
    extract.parse_html(f"<p>{'[](' * 50_000}</p>", _PAGE)
    index._LINK_RE.findall("[a](http://x" * 50_000)
    tool._TYPED_ADDRESS_RE.findall("a." * 50_000)
    assert time.perf_counter() - started < 2.0


def test_long_runs_of_spaces_are_parsed_quickly() -> None:
    started = time.perf_counter()
    extract.parse_html(f"<p>[{' ' * 20_000}</p><p>[{chr(10) * 20_000}</p>", _PAGE)
    assert time.perf_counter() - started < 2.0
