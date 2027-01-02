"""Fetch CMU pages for live page reads and for the crawler.

The model chooses which page to read, and a page can contain any text or redirect to any
URL. Every URL, including each redirect target, must therefore use HTTPS on a cmu.edu
host that resolves only to public IP addresses.
"""

import asyncio
import ipaddress
import re
import socket
from dataclasses import dataclass
from urllib.parse import SplitResult, urljoin, urlsplit, urlunsplit

import httpx
from langchain_core.tools import ToolException

from .extract import Section, parse_html

# Maximum time to fetch one page, including redirects, in seconds.
_TIMEOUT_SECONDS = 6.0
_MAX_REDIRECTS = 4
# The largest listed page is about 150 KB.
_MAX_BYTES = 2 * 1024 * 1024
# User agent identifying Bark and providing a contact link for site administrators.
USER_AGENT = "Bark/1.0 (+https://bark.scottylabs.org)"

_HTML_TYPES = frozenset(("text/html", "application/xhtml+xml"))
# Common web encodings. Others are decoded as UTF-8, because some of Python's codecs fail on ordinary text or take quadratic time.
_CHARSETS = frozenset(
    ["utf-8", "us-ascii", "iso-8859-1", "iso-8859-15", "windows-1252", "utf-16"]
)
_HOST_RE = re.compile(r"(?:[a-z0-9-]{1,63}\.)*cmu\.edu")
_SIGN_IN_HOST = "login.cmu.edu"
# A page with a password field and less text than this is treated as a sign-in form.
_SIGN_IN_MAX_CHARS = 1_000


class PageReadError(ToolException):
    """Raised when a page cannot be read. The model receives the message."""


@dataclass(frozen=True)
class LivePage:
    """A page that was just fetched."""

    url: str
    title: str
    sections: list[Section]
    # URLs extracted from the page, including links in navigation menus.
    links: list[str]


def _checked(url: str) -> SplitResult:
    """Validate a URL, and return its parts without the fragment.

    Only the default HTTPS port of a cmu.edu host is allowed, so that neither the model
    nor a page can direct a request to another service. Many CMU links still use HTTP,
    so they are upgraded to HTTPS. Raise PageReadError for any other scheme, host, or
    port, and for a URL with credentials.
    """
    try:
        parts = urlsplit(url.strip())
        host, port = parts.hostname or "", parts.port
    except ValueError:
        raise PageReadError("Invalid URL.") from None
    if (
        parts.scheme not in ("http", "https")
        or not _HOST_RE.fullmatch(host)
        or port not in (None, 443)
        or "@" in parts.netloc
    ):
        raise PageReadError("Only public pages on cmu.edu can be opened.")
    if host == _SIGN_IN_HOST:
        raise PageReadError("This page requires a CMU login.")
    return SplitResult("https", host, parts.path or "/", parts.query, "")


async def _public_address(host: str) -> str:
    """Resolve a hostname and reject any non-public IPv4 addresses.

    Raise PageReadError if the hostname has no IPv4 address or if any of its addresses
    is not public. Connect directly to the returned IP address to prevent DNS rebinding,
    where a second lookup resolves to an internal service.
    """
    loop = asyncio.get_running_loop()
    try:
        found = await loop.getaddrinfo(
            host, 443, family=socket.AF_INET, type=socket.SOCK_STREAM
        )
    except (OSError, UnicodeError):
        found = []
    addresses = [str(entry[4][0]) for entry in found]
    if not addresses or not all(
        ipaddress.ip_address(address).is_global for address in addresses
    ):
        raise PageReadError("This page could not be reached.")
    return addresses[0]


def _client() -> httpx.AsyncClient:
    """Return an HTTP client that ignores proxy settings.

    It does not follow redirects, because each target must be validated first.
    """
    return httpx.AsyncClient(timeout=_TIMEOUT_SECONDS, trust_env=False)


async def _get(client: httpx.AsyncClient, url: SplitResult) -> tuple[str, str, str]:
    """Fetch a validated URL, and return (redirect target, content type, text)."""
    host = url.netloc
    address = await _public_address(host)
    request = client.build_request(
        "GET",
        urlunsplit(url._replace(netloc=address)),
        headers={
            "Host": host,
            "User-Agent": USER_AGENT,
            # A small compressed response could expand and exhaust memory.
            "Accept-Encoding": "identity",
        },
        # Verify the certificate against the hostname instead of the IP address.
        extensions={"sni_hostname": host},
    )
    response = await client.send(request, stream=True)
    try:
        if response.has_redirect_location:
            return urljoin(urlunsplit(url), response.headers["location"]), "", ""
        if response.status_code in (401, 403):
            raise PageReadError("This page does not allow access.")
        if response.status_code in (404, 410):
            raise PageReadError("This page does not exist. Do not link to it.")
        if response.status_code != httpx.codes.OK:
            raise PageReadError(f"This page returned HTTP {response.status_code}.")
        kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if kind not in _HTML_TYPES and kind != "text/plain":
            raise PageReadError("This URL points to an unsupported file type.")
        if response.headers.get("content-encoding", "identity") != "identity":
            raise PageReadError("This page uses an unsupported content encoding.")
        body = bytearray()
        async for chunk in response.aiter_raw():
            body += chunk
            if len(body) > _MAX_BYTES:
                raise PageReadError("This page is too large to read.")
    finally:
        await response.aclose()
    charset = (response.charset_encoding or "").lower()
    encoding = charset if charset in _CHARSETS else "utf-8"
    return "", kind, body.decode(encoding, errors="replace")


async def read_page(url: str) -> LivePage:
    """Fetch and parse a CMU page. Raise PageReadError with the reason if this fails."""
    target = _checked(url)
    try:
        async with asyncio.timeout(_TIMEOUT_SECONDS), _client() as client:
            for _ in range(_MAX_REDIRECTS + 1):
                redirect, kind, text = await _get(client, target)
                if not redirect:
                    break
                target = _checked(redirect)
            else:
                raise PageReadError("This page exceeded the redirect limit.")
    except (TimeoutError, httpx.HTTPError, httpx.InvalidURL):
        raise PageReadError("This page could not be reached.") from None

    address = urlunsplit(target)
    if kind == "text/plain":
        text = text.replace("\0", "").strip()
        return LivePage(address, "", [Section("", text)], [])
    # Parse in a thread, because a large page would block the event loop.
    page = await asyncio.to_thread(parse_html, text, address)
    length = sum(len(section.text) for section in page.sections)
    if 'type="password"' in text.lower() and length < _SIGN_IN_MAX_CHARS:
        raise PageReadError("This page requires a login.")
    if not length:
        raise PageReadError("This page has no readable text.")
    return LivePage(address, page.title, page.sections, page.links)
