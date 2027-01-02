"""Crawl CMU pages that are not listed in pages.json.

The general crawl follows links up to two levels from the listed pages. The department
websites in departments.json and the student office websites in offices.json are crawled
more deeply. They have thousands of pages, so each has its own page limit and cannot use
up the budget of the others. A final pass adds more distant pages from the sections that
the listed pages cover well.
"""

import asyncio
import contextlib
import json
import logging
import re
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Iterable
from pathlib import Path
from posixpath import normpath
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

from .live import USER_AGENT, LivePage, PageReadError, read_page

logger = logging.getLogger(__name__)

_LINK_DEPTH = 2
# Maximum number of URLs to fetch in the general crawl. CMU pages link to thousands more, so the URLs most likely to help students come first. URLs discovered on hosts with a crawl delay are limited by time instead.
_MAX_LINKED_PAGES = 2_700
# Maximum number of more distant URLs to fetch in the final pass.
_MAX_OTHER_PAGES = 500
_MAX_CONCURRENT_FETCHES = 4
# Maximum number of hosts at each crawl level. CMU pages link to about 200.
_MAX_SITES = 500
# Maximum time to spend on the crawl delays of one host at each level, in seconds.
# It limits the number of pages fetched from that host.
_MAX_SITE_DELAY_SECONDS = 600

_CMU_HOST_RE = re.compile(r"(?:[a-z0-9-]{1,63}\.)*cmu\.edu")
# URLs to exclude. Sign-in pages and files cannot be read, and staging pages are drafts.
# Personal pages are excluded because anyone with a CMU account can publish one.
_UNSUITABLE_RE = re.compile(
    r"//(?:login|cms-staging\.andrew)\.cmu\.edu|"
    r"/~|cmu\.edu/(?:user|afs)(?:[/?]|$)|"
    r"\.(?:pdf|docx?|xlsx?|pptx?|zip|ics|mp4|png|jpe?g|gif)(?:\?|$)",
    re.IGNORECASE,
)
# URL path segments for news, staff directories, and pages for employees, alumni, or donors. In a sample of 1,800 linked pages, 6% of the pages with such a segment were relevant to students, compared with 63% of the others.
_NOT_FOR_STUDENTS_RE = re.compile(
    # The lookahead keeps matching linear for a segment that repeats "news" many times.
    r"/(?:(?=[a-z-]*news)[a-z-]*+|friday-email|stories|archives?|people|directory|bios?|media|press|"
    # Staff pages under /about/ and /contact/ tell students whom to contact.
    r"[a-z-]*faculty|(?<!/about/)(?<!/contact/)[a-z-]*staff|hr|finance|procurement[a-z]*|leadership|"
    r"alumni|engage|giving|donors?|employers?|vendors?|brand|marketing[a-z-]*)"
    r"(?:[/.]|$)",
    re.IGNORECASE,
)
# Homepages of CMU's schools and departments, from the university's A-Z index.
# Every page below a homepage URL belongs to that department.
_DEPARTMENTS: dict[str, list[str]] = json.loads(
    Path(__file__).with_name("departments.json").read_text(encoding="utf-8")
)
# Homepages of student offices, from the same A-Z index. pages.json lists less than 5% of their pages, so the general crawl would reach them last. Crawling them like departments gives each office its own page limit.
_OFFICES: list[str] = json.loads(
    Path(__file__).with_name("offices.json").read_text(encoding="utf-8")
)
# Maximum number of pages from one department or office, and the number of crawl levels,
# including the homepage.
_MAX_DEPARTMENT_PAGES = 80
_DEPARTMENT_DEPTH = 4
# Words in the URL paths of program and student service pages. A department's crawl fetches these pages first.
_PROGRAM_RE = re.compile(
    r"academic|education|"
    r"major|minor|undergrad|graduate|master|ph-?d|doctor|program|degree|curricul|"
    r"course|require|admission|apply|deadline|fee|tuition|fund|financial|advis|form|"
    r"polic|handbook|facilit|contact|faq|student|concentration|certificate|thesis",
    re.IGNORECASE,
)
# A course number in a URL. Pages about single courses have a lower priority, because
# Bark has a separate tool for course lookups.
_COURSE_NUMBER_RE = re.compile(r"(?<!\d)\d{2}-?\d{3}(?!\d)")
# URL path segments for events, profiles, and archives on department websites.
_NOT_ABOUT_STUDYING_RE = re.compile(
    r"/(?:(?:[a-z]+-)?events?|blog|works|spotlights?|profiles?|our-people|persons?|"
    r"team|filter|fellows-and-alumni|success-stories|case-studies|magazine|"
    r"20[0-2]\d)(?:[/.-]|$)",
    re.IGNORECASE,
)
# URL path segments for research and related pages. They do not exclude a page in a section for students, such as "undergraduate/research-opportunities".
_RESEARCH_RE = re.compile(
    r"/(?:research|labs?|publications?|projects?|awards?|seminars?|calendar|jobs)"
    r"(?:[/.-]|$)",
    re.IGNORECASE,
)
_FOR_STUDENTS_RE = re.compile(
    r"student|undergrad|graduate|academic|education|course|admission|funding",
    re.IGNORECASE,
)
# The general crawl starts with sections where at least this share of the known pages is listed. In the same sample, 70% of the pages in these sections were relevant to students, compared with 40% in other sections.
_MIN_INDEXED_SHARE = 0.05


def address_key(url: str) -> str:
    """Normalize a URL for comparison and deduplication.

    Remove the scheme, `www.`, the fragment, `index.html`, `index.php`, and a trailing
    slash. Decode `%20`, and write the host in lowercase.
    """
    address = url.strip().split("#")[0].replace("%20", " ")
    address = re.sub(
        r"^https?://(?:www\.)?([^/?]*)",
        lambda match: match[1].lower(),
        address,
        flags=re.IGNORECASE,
    )
    address = re.sub(r"/index(\.|%2e)php(?=/|$)", "", address, flags=re.IGNORECASE)
    return address.removesuffix("/index.html").rstrip("/")


def _site(url: str) -> str:
    """Return the host of a URL."""
    return urlsplit(url).netloc.lower()


def _is_unsuitable(url: str) -> bool:
    """Return whether a URL is excluded from the crawl.

    Decode and normalize the path first, because a web server treats `//user/` and
    `/%75ser/` like `/user/`.
    """
    parts = urlsplit(url)
    path = normpath(f"/{unquote(parts.path).lstrip('/')}")
    return bool(_UNSUITABLE_RE.search(urlunsplit(parts._replace(path=path))))


def _site_section(key: str) -> str:
    """Return the host and the first path segment of a normalized URL."""
    return "/".join(key.split("?")[0].split("/")[:2])


def _department_of(url: str, departments: Iterable[str]) -> str | None:
    """Return the key of the most specific department that contains a URL."""
    key = address_key(url).split("?")[0]
    while key:
        if key in departments:
            return key
        key = key.rpartition("/")[0]
    return None


def _path_within_site(url: str, sites: Iterable[str]) -> str:
    """Return the URL path below the homepage of its department or office.

    Return the whole path if the URL belongs to neither.
    """
    site = _department_of(url, sites)
    if site is None:
        return urlsplit(url).path
    return address_key(url).split("?")[0].removeprefix(site)


def _is_about_studying(url: str) -> bool:
    """Return whether a URL path suggests a program or student service page."""
    path = urlsplit(url).path
    return bool(_PROGRAM_RE.search(path)) and not (
        _COURSE_NUMBER_RE.search(path) or _mentions_research(url)
    )


def _path_length(url: str) -> tuple[bool, int]:
    """Return a sort key that puts shallow pages first and query URLs last."""
    path, _, query = address_key(url).partition("?")
    return bool(query), path.count("/")


def _mentions_research(url: str) -> bool:
    """Return whether a URL path has a segment for research or awards."""
    return bool(_RESEARCH_RE.search(urlsplit(url).path))


def _is_about_research(path: str) -> bool:
    """Return whether a path is for research outside a section for students."""
    found = _RESEARCH_RE.search(path)
    return bool(found) and not _FOR_STUDENTS_RE.search(path[: found.start()])


def _new_pages(
    links: Iterable[str], known: set[str], sites: Iterable[str] = ()
) -> list[str]:
    """Return new CMU URLs that may help students, and add them to `known`.

    `sites` are the keys of departments and offices. Their homepage URL may contain a
    word that is excluded elsewhere, such as "bio" for Biological Sciences.
    """
    pages: list[str] = []
    for link in links:
        try:
            parts = urlsplit(link)
        except ValueError:
            continue
        if (
            _CMU_HOST_RE.fullmatch(parts.netloc.lower())
            and address_key(link) not in known
            and not _is_unsuitable(link)
            and not _NOT_FOR_STUDENTS_RE.search(_path_within_site(link, sites))
        ):
            known.add(address_key(link))
            pages.append(link)
    return pages


async def _crawling_rules(host: str) -> tuple[RobotFileParser, float]:
    """Load the `robots.txt` rules of a host and its crawl delay in seconds.

    If the file cannot be fetched, allow all pages. If it is malformed, allow none.
    """
    rules = RobotFileParser()
    try:
        page = await read_page(f"https://{host}/robots.txt")
        rules.parse(page.sections[0].text.splitlines())
        return rules, float(rules.crawl_delay(USER_AGENT) or 0)
    except PageReadError:
        rules.parse([])
    except Exception as exc:  # noqa: BLE001 - the rules can contain anything
        logger.warning("cannot parse robots.txt of %s (%s)", host, type(exc).__name__)
        rules = RobotFileParser()
        rules.parse(["User-agent: *", "Disallow: /"])
    return rules, 0.0


async def _wait(seconds: float) -> None:
    """Wait between requests to a host with a crawl delay."""
    await asyncio.sleep(seconds)


async def _allowed_pages(urls: list[str]) -> tuple[list[str], dict[str, float]]:
    """Filter URLs against `robots.txt`, and return the crawl delay of each slow host.

    A slow host keeps only as many URLs as its delay allows at one crawl level.
    """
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
    """Fetch pages concurrently, and return the readable ones by requested URL.

    Each host in `delays` is fetched sequentially, with its delay between requests.
    """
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
    # Preserve the order of the URLs, which determines which duplicate page is kept.
    return {url: pages[url] for url in urls if url in pages}


class _Departments:
    """Schedule the pages of each department and office within its page limit."""

    def __init__(self) -> None:
        # Homepage URLs by key. The keys of a department's pages start with its key.
        self._offices = {address_key(url): url for url in _OFFICES}
        self.home_pages = self._offices | {
            address_key(url): url for school in _DEPARTMENTS.values() for url in school
        }
        # URLs waiting to be fetched, and the number of pages fetched so far.
        self._waiting: dict[str, list[str]] = {name: [] for name in self.home_pages}
        self._read: Counter[str] = Counter()

    def set_aside(self, urls: Iterable[str]) -> list[str]:
        """Queue the URLs of departments and offices, and return the others.

        Drop a department's pages about events, people, and general research.
        """
        others: list[str] = []
        for url in urls:
            name = _department_of(url, self.home_pages)
            if name is None:
                others.append(url)
            elif name in self._offices or not (
                _NOT_ABOUT_STUDYING_RE.search(urlsplit(url).path)
                or _is_about_research(urlsplit(url).path)
            ):
                self._waiting[name].append(url)
        return others

    def next_pages(self, names: Iterable[str], depth: int) -> list[str]:
        """Return the URLs to fetch from the given departments at this level."""
        chosen: list[str] = []
        for name in names:
            waiting = self._waiting[name]
            pages = [
                url
                for url in waiting
                if address_key(url) in self.home_pages or _is_about_studying(url)
            ]
            # Pages closer to the homepage are more general, so they come first.
            pages.sort(key=_path_length)
            # At the last level, use the remaining crawl budget for lower-priority pages, with research pages last.
            if depth == _DEPARTMENT_DEPTH - 1:
                first = set(pages)
                others = [url for url in waiting if url not in first]
                others.sort(
                    key=lambda url: (_mentions_research(url), _path_length(url))
                )
                pages += others
            pages = pages[: _MAX_DEPARTMENT_PAGES - self._read[name]]
            taken = set(pages)
            self._waiting[name] = [url for url in waiting if url not in taken]
            chosen += pages
        return chosen

    def count(self, urls: Iterable[str]) -> None:
        """Count fetched pages toward the limits. Broken links do not count."""
        names = (_department_of(url, self.home_pages) for url in urls)
        self._read.update(name for name in names if name)


class _Crawl:
    """Crawl linked pages in stages.

    Slow hosts, which set a crawl delay in `robots.txt`, are crawled at the same time as
    the others, because most of that time is spent waiting.
    """

    def __init__(self, indexed: Iterable[str], links: Iterable[str]) -> None:
        self._links = links
        self._known = {address_key(url) for url in indexed}
        self._indexed_pages = Counter(_site_section(key) for key in self._known)
        # Final URLs of the fetched pages. Several URLs can redirect to the same page,
        # which may be a listed one.
        self._read = set(self._known)
        self._departments = _Departments()
        # URLs beyond the crawl depth that belong to no department or office.
        self._others: list[str] = []
        self._delays: dict[str, float] = {}
        # URLs on slow hosts that each level of the general crawl has found.
        loop = asyncio.get_running_loop()
        self._slow: list[asyncio.Future[list[str]]] = [
            loop.create_future() for _ in range(_LINK_DEPTH)
        ]

    def _unread(self, pages: dict[str, LivePage]) -> dict[str, LivePage]:
        """Deduplicate fetched pages by their final URL."""
        new: dict[str, LivePage] = {}
        for url, page in pages.items():
            # An allowed URL can redirect to an excluded one.
            if address_key(page.url) not in self._read and not (
                _is_unsuitable(page.url)
            ):
                self._read.add(address_key(page.url))
                new[url] = page
        return new

    def _follow(self, links: Iterable[str]) -> list[str]:
        """Queue new department and office URLs, and return the other new URLs."""
        sites = self._departments.home_pages
        return self._departments.set_aside(_new_pages(links, self._known, sites))

    def _most_indexed_first(
        self, urls: list[str], *, skip_others: bool = False
    ) -> list[str]:
        """Sort URLs by the share of their section that is listed.

        With `skip_others`, drop the sections below the minimum share.
        """
        all_pages = Counter(_site_section(key) for key in self._known)

        def share(url: str) -> float:
            section = _site_section(address_key(url))
            value = self._indexed_pages[section] / all_pages[section]
            return value if value >= _MIN_INDEXED_SHARE else 0.0

        if skip_others:
            urls = [url for url in urls if share(url)]
        return sorted(urls, key=share, reverse=True)

    async def prepare(self) -> None:
        """Queue the department and office homepages, and load their crawl delays."""
        homes = self._departments.home_pages
        self._follow(homes.values())
        _, self._delays = await _allowed_pages(list(homes.values()))

    def _department_names(self, *, slow: bool) -> list[str]:
        """Return the departments on slow hosts, or those on other hosts."""
        homes = self._departments.home_pages.items()
        return [name for name, url in homes if (_site(url) in self._delays) == slow]

    async def quick_sites(self) -> AsyncGenerator[dict[str, LivePage]]:
        """Crawl hosts without a delay, with departments and offices last."""
        links = self._links
        remaining = _MAX_LINKED_PAGES
        for level in range(_LINK_DEPTH):
            urls = self._most_indexed_first(self._follow(links))
            urls, found = await _allowed_pages(urls)
            urls = urls[:remaining]
            remaining -= len(urls)
            self._delays |= found
            slow = [url for url in urls if _site(url) in self._delays]
            self._slow[level].set_result(slow)
            urls = [url for url in urls if _site(url) not in self._delays]
            pages = await _read_pages(urls, {})
            yield self._unread(pages)
            links = [link for page in pages.values() for link in page.links]
        self._others += self._follow(links)

        async for pages in self.quick_departments():
            yield pages

    async def quick_departments(self) -> AsyncGenerator[dict[str, LivePage]]:
        """Crawl the queued department and office pages on hosts without a delay."""
        names = self._department_names(slow=False)
        for depth in range(_DEPARTMENT_DEPTH):
            urls = self._departments.next_pages(names, depth)
            urls, found = await _allowed_pages(urls)
            pages = await _read_pages(urls, found)
            self._departments.count(pages)
            links = [link for page in pages.values() for link in page.links]
            self._others += self._follow(links)
            yield self._unread(pages)

    async def slow_sites(self) -> AsyncGenerator[dict[str, LivePage]]:
        """Crawl slow hosts, where the delay limits the number of pages."""
        names = self._department_names(slow=True)
        # URLs found on slow hosts, followed to the same depth as the general crawl.
        linked: list[str] = []
        for depth in range(_DEPARTMENT_DEPTH):
            urls = [*await self._slow[depth], *linked] if depth < _LINK_DEPTH else []
            urls += self._departments.next_pages(names, depth)
            urls, found = await _allowed_pages(urls)
            self._delays |= found
            pages = await _read_pages(urls, self._delays)
            self._departments.count(pages)
            links = [link for page in pages.values() for link in page.links]
            others = self._follow(links)
            linked = [url for url in others if _site(url) in self._delays]
            self._others += [url for url in others if _site(url) not in self._delays]
            yield self._unread(pages)

    async def other_pages(self) -> dict[str, LivePage]:
        """Fetch more distant pages from sections that the listed pages cover well."""
        urls = self._most_indexed_first(self._others, skip_others=True)
        urls, found = await _allowed_pages(urls[:_MAX_OTHER_PAGES])
        self._delays |= found
        urls = [url for url in urls if _site(url) not in self._delays]
        return self._unread(await _read_pages(urls, {}))


async def _as_they_come(
    *streams: AsyncIterator[dict[str, LivePage]],
) -> AsyncGenerator[dict[str, LivePage]]:
    """Yield crawl stages from several streams in the order in which they finish."""
    waiting = {asyncio.ensure_future(anext(stream)): stream for stream in streams}
    try:
        while waiting:
            done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                stream = waiting.pop(task)
                try:
                    pages = task.result()
                except StopAsyncIteration:
                    continue
                waiting[asyncio.ensure_future(anext(stream))] = stream
                yield pages
    finally:
        for task in waiting:
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)


async def find_linked_pages(
    indexed: Iterable[str], links: Iterable[str]
) -> AsyncGenerator[dict[str, LivePage]]:
    """Crawl linked pages, and yield them in stages by requested URL.

    Stages let the caller index most pages before the crawl ends.

    `indexed` are the URLs already in the index, and `links` are the URLs found on those
    pages, including navigation menus. The listed pages were chosen for students, so the
    crawl starts with the sections that they cover best.
    """
    crawl = _Crawl(indexed, links)
    await crawl.prepare()
    stages = _as_they_come(crawl.quick_sites(), crawl.slow_sites())
    async with contextlib.aclosing(stages):
        async for pages in stages:
            yield pages
    # Slow hosts can link to departments whose crawl has already finished.
    async for pages in crawl.quick_departments():
        yield pages
    yield await crawl.other_pages()
