"""Find the CMU pages that are one or two links away from the indexed pages."""

import asyncio
import logging
import re
from collections import Counter
from collections.abc import AsyncIterator, Iterable
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from .live import USER_AGENT, LivePage, PageReadError, read_page

logger = logging.getLogger(__name__)

_LINK_DEPTH = 2
# Maximum number of addresses to fetch, not counting those found on slow sites. CMU pages link to thousands more, so the ones that are most likely to help students are read first.
_MAX_LINKED_PAGES = 3_500
_MAX_CONCURRENT_FETCHES = 4
# Maximum number of sites at each level. The pages link to about 200.
_MAX_SITES = 500
# Some sites ask for a delay between requests. At each level, only as many of their pages are read as fit in this time.
_MAX_SITE_DELAY_SECONDS = 600

_CMU_HOST_RE = re.compile(r"(?:[a-z0-9-]{1,63}\.)*cmu\.edu")
# Files and sign-in pages cannot be read, and staging pages are drafts.
_UNSUITABLE_RE = re.compile(
    r"//(?:login|cms-staging\.andrew)\.cmu\.edu|"
    r"\.(?:pdf|docx?|xlsx?|pptx?|zip|ics|mp4|png|jpe?g|gif)(?:\?|$)",
    re.IGNORECASE,
)
# Parts of a path that mark news, staff directories, and pages for employees, alumni,
# or donors. In a sample of 1,800 linked pages, 6% of these pages were for students,
# compared with 63% of the others.
_NOT_FOR_STUDENTS_RE = re.compile(
    r"/(?:[a-z-]*news[a-z-]*|stories|archives?|people|directory|bios?|media|press|"
    r"[a-z-]*faculty|[a-z-]*staff|hr|finance|procurement[a-z]*|leadership|"
    r"alumni|engage|giving|donors?|employers?|vendors?|brand|marketing[a-z-]*)"
    r"(?:[/.]|$)",
    re.IGNORECASE,
)
# Sections of the website in which the index has at least this share of the pages are read first. In the same sample, 70% of their pages were for students, compared with
# 40% in other sections.
_MIN_INDEXED_SHARE = 0.05


def address_key(url: str) -> str:
    """Return a form of an address that ignores differences with no effect.

    These are the scheme, `www.`, the fragment, `index.html`, and a final slash.
    """
    address = url.strip().split("#")[0]
    address = re.sub(r"^https?://(www\.)?", "", address, flags=re.IGNORECASE)
    return address.removesuffix("index.html").rstrip("/")


def _site(url: str) -> str:
    """Return the host of an address."""
    return urlsplit(url).netloc.lower()


def _site_section(key: str) -> str:
    """Return the part of the CMU website that an address belongs to."""
    return "/".join(key.split("?")[0].split("/")[:2])


def _new_pages(links: Iterable[str], known: set[str]) -> list[str]:
    """Return the links to unknown CMU pages for students, and mark them as known."""
    pages: list[str] = []
    for link in links:
        try:
            parts = urlsplit(link)
        except ValueError:
            continue
        if (
            _CMU_HOST_RE.fullmatch(parts.netloc.lower())
            and address_key(link) not in known
            and not _UNSUITABLE_RE.search(link)
            and not _NOT_FOR_STUDENTS_RE.search(parts.path)
        ):
            known.add(address_key(link))
            pages.append(link)
    return pages


async def _crawling_rules(host: str) -> tuple[RobotFileParser, float]:
    """Return the rules that a site sets for crawlers, and its delay in seconds.

    A site without rules can be read. A site with malformed rules is skipped.
    """
    rules = RobotFileParser()
    try:
        page = await read_page(f"https://{host}/robots.txt")
        rules.parse(page.sections[0].text.splitlines())
        return rules, float(rules.crawl_delay(USER_AGENT) or 0)
    except PageReadError:
        rules.parse([])
    except Exception as exc:  # noqa: BLE001 - the rules can contain anything
        logger.warning("cannot read the rules of %s (%s)", host, type(exc).__name__)
        rules = RobotFileParser()
        rules.parse(["User-agent: *", "Disallow: /"])
    return rules, 0.0


async def _wait(seconds: float) -> None:
    """Wait between requests to a site that asks for it."""
    await asyncio.sleep(seconds)


async def _allowed_pages(urls: list[str]) -> tuple[list[str], dict[str, float]]:
    """Return the addresses that may be read, and the delay that each site asks for."""
    limit = asyncio.Semaphore(_MAX_CONCURRENT_FETCHES)

    async def read_rules(host: str) -> tuple[RobotFileParser, float]:
        async with limit:
            return await _crawling_rules(host)

    hosts = list(dict.fromkeys(_site(url) for url in urls))[:_MAX_SITES]
    found = await asyncio.gather(*(read_rules(host) for host in hosts))
    rules = {host: site for host, (site, _) in zip(hosts, found, strict=True)}
    delays = {
        host: delay for host, (_, delay) in zip(hosts, found, strict=True) if delay
    }
    counts: Counter[str] = Counter()
    allowed: list[str] = []
    for url in urls:
        host = _site(url)
        if host in rules and rules[host].can_fetch(USER_AGENT, url):
            counts[host] += 1
            if counts[host] * delays.get(host, 0) <= _MAX_SITE_DELAY_SECONDS:
                allowed.append(url)
    return allowed, delays


async def _read_pages(urls: list[str], delays: dict[str, float]) -> dict[str, LivePage]:
    """Fetch the pages that the model could open, by address."""
    limit = asyncio.Semaphore(_MAX_CONCURRENT_FETCHES)
    pages: dict[str, LivePage] = {}

    async def read(url: str) -> None:
        async with limit:
            try:
                pages[url] = await read_page(url)
            except PageReadError:
                pass
            except Exception as exc:  # noqa: BLE001 - one page cannot stop the crawl
                logger.warning("cannot read %s (%s)", url, type(exc).__name__)

    async def read_slowly(host: str) -> None:
        for url in urls:
            if _site(url) == host:
                await read(url)
                await _wait(delays[host])

    await asyncio.gather(
        *(read_slowly(host) for host in delays),
        *(read(url) for url in urls if _site(url) not in delays),
    )
    # Keep the order of the addresses, which decides between pages that are the same.
    return {url: pages[url] for url in urls if url in pages}


async def find_linked_pages(
    indexed: Iterable[str], links: Iterable[str]
) -> AsyncIterator[dict[str, LivePage]]:
    """Yield the CMU pages that the indexed pages lead to, by the linked address.

    The pages come in stages, so that most of them can be used early. Sites that ask
    for a delay between requests come last.

    `links` are the links of the indexed pages, including their menus. The indexed
    pages were chosen for students, so the sections of the website that they cover
    most completely are read first.
    """
    known = {address_key(url) for url in indexed}
    indexed_pages = Counter(_site_section(key) for key in known)
    # Several addresses can redirect to the same page, which may be an indexed one.
    read = set(known)

    def unread(pages: dict[str, LivePage]) -> dict[str, LivePage]:
        new: dict[str, LivePage] = {}
        for url, page in pages.items():
            if address_key(page.url) not in read:
                read.add(address_key(page.url))
                new[url] = page
        return new

    remaining = _MAX_LINKED_PAGES
    delays: dict[str, float] = {}
    # The pages on sites with a delay, for each level.
    slow: list[list[str]] = []
    for _ in range(_LINK_DEPTH):
        urls = _new_pages(links, known)
        all_pages = Counter(_site_section(key) for key in known)
        shares = {name: indexed_pages[name] / all_pages[name] for name in all_pages}

        def share(url: str, shares: dict[str, float] = shares) -> float:
            value = shares[_site_section(address_key(url))]
            return value if value >= _MIN_INDEXED_SHARE else 0.0

        urls.sort(key=share, reverse=True)
        urls, found = await _allowed_pages(urls)
        urls = urls[:remaining]
        remaining -= len(urls)
        delays |= found
        slow.append([url for url in urls if _site(url) in delays])
        pages = await _read_pages([url for url in urls if _site(url) not in delays], {})
        yield unread(pages)
        links = [link for page in pages.values() for link in page.links]

    links = []
    for urls in slow:
        # Follow the links within these sites. The delay limits the number of pages.
        linked = [url for url in _new_pages(links, known) if _site(url) in delays]
        allowed, _ = await _allowed_pages([*urls, *linked])
        pages = await _read_pages(allowed, delays)
        yield unread(pages)
        links = [link for page in pages.values() for link in page.links]
