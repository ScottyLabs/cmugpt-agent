"""Unit tests for opening CMU pages that are not in the index.

Name lookups and HTTP responses are faked, so nothing here reaches the network.
"""

import asyncio
import socket
import time
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np
import pytest

from cmugpt.knowledge import extract, index, live, tool
from cmugpt.knowledge.extract import Section
from cmugpt.knowledge.index import Passage
from cmugpt.knowledge.keywords import KeywordIndex
from cmugpt.knowledge.live import PageReadError, read_page

_PAGE = "https://www.cmu.edu/gym/"
_PUBLIC_ADDRESS = "128.2.42.52"


class FakeWeb:
    """Answer requests by address, and record the requests and name lookups."""

    def __init__(self) -> None:
        self.pages: dict[str, httpx.Response] = {}
        # Every other host has a public address, so that only the address rules can stop a request.
        self.addresses: dict[str, list[str]] = {}
        self.requests: list[httpx.Request] = []
        self.delay = 0.0

    def add(self, url: str, body: str, **headers: str) -> None:
        """Serve an HTML page."""
        self.pages[url] = httpx.Response(
            200, text=body, headers={"content-type": "text/html", **headers}
        )

    def redirect(self, url: str, target: str) -> None:
        """Redirect one address to another."""
        self.pages[url] = httpx.Response(302, headers={"location": target})

    def look_up(self, host: str, port: int, *_: Any, **__: Any) -> list[Any]:
        """Stand in for socket.getaddrinfo."""
        addresses = self.addresses.get(host, [_PUBLIC_ADDRESS])
        if not addresses:
            raise socket.gaierror
        kind = (socket.AF_INET, socket.SOCK_STREAM, 6, "")
        return [(*kind, (address, port)) for address in addresses]

    async def respond(self, request: httpx.Request) -> httpx.Response:
        """Answer one request."""
        self.requests.append(request)
        await asyncio.sleep(self.delay)
        url = f"{request.url.scheme}://{request.headers['host']}{request.url.path}"
        response = self.pages.get(url, httpx.Response(404))
        if not response.is_stream_consumed:
            return response
        # Send the body as a stream, as a real server does.
        return httpx.Response(
            response.status_code,
            headers=response.headers,
            stream=httpx.ByteStream(response.content),
        )


@pytest.fixture
def web(monkeypatch: pytest.MonkeyPatch) -> FakeWeb:
    """Replace name lookups and HTTP requests."""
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
        # The name does not exist.
        [],
        ["127.0.0.1"],
        ["10.0.0.5"],
        ["169.254.169.254"],
        ["100.64.0.1"],
        # One public address does not make the others safe.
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
    # The certificate is checked against the name, not the address.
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
    with pytest.raises(PageReadError, match="too many times"):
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
        (httpx.Response(200, content=b"%PDF"), "a file"),
        (httpx.Response(200, json={}), "a file"),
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
            "could not be read",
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


async def test_nul_characters_are_removed(web: FakeWeb) -> None:
    # PostgreSQL cannot store them.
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
    # A page from the index can lead to the next one within the same answer.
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


def test_keyword_scores() -> None:
    texts = ["Printers in Porter Hall", "The printer", "Dining hours", ""]
    scores = KeywordIndex(texts).scores("Where is the PRINTER in Porter Hall at CMU?")
    # A text with more of the words scores higher, and other endings match.
    assert set(scores) == {0, 1} and scores[0] > scores[1]
    assert KeywordIndex(texts).scores("what is the") == {}
    assert KeywordIndex([]).scores("printer") == {}


def test_long_runs_of_spaces_are_parsed_quickly() -> None:
    # A slow pattern would block every other request while a page is parsed.
    started = time.perf_counter()
    extract.parse_html(f"<p>[{' ' * 20_000}</p><p>[{chr(10) * 20_000}</p>", _PAGE)
    assert time.perf_counter() - started < 2.0
