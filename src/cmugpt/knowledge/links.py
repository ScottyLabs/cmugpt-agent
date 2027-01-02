"""Find CMU pages that are not listed in pages.json.

They are the pages that are one or two links away from the indexed pages, and pages of
the departments in departments.json and the student offices in offices.json. These
sites have thousands of pages, so each has its own limit and cannot push out the others.
"""

import asyncio
import contextlib
import json
import logging
import re
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Iterable
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

from .live import USER_AGENT, LivePage, PageReadError, read_page

logger = logging.getLogger(__name__)

_LINK_DEPTH = 2
# Maximum number of addresses to fetch, not counting those found on slow sites. CMU pages link to thousands more, so the ones that are most likely to help students are read first.
_MAX_LINKED_PAGES = 2_700
# Maximum number of pages to add that are further away, in sections for students.
_MAX_OTHER_PAGES = 500
_MAX_CONCURRENT_FETCHES = 4
# Maximum number of sites at each level. The pages link to about 200.
_MAX_SITES = 500
# Some sites ask for a delay between requests. At each level, only as many of their pages are read as fit in this time.
_MAX_SITE_DELAY_SECONDS = 600

_CMU_HOST_RE = re.compile(r"(?:[a-z0-9-]{1,63}\.)*cmu\.edu")
# Files and sign-in pages cannot be read, and staging pages are drafts. Anyone with an account can publish a personal page, so the index does not include them.
_UNSUITABLE_RE = re.compile(
    r"//(?:login|cms-staging\.andrew)\.cmu\.edu|"
    r"/(?:~|%7e)|andrew\.cmu\.edu/(?:user|afs)/|"
    r"\.(?:pdf|docx?|xlsx?|pptx?|zip|ics|mp4|png|jpe?g|gif)(?:\?|$)",
    re.IGNORECASE,
)
# Parts of a path that mark news, staff directories, and pages for employees, alumni,
# or donors. In a sample of 1,800 linked pages, 6% of these pages were for students,
# compared with 63% of the others.
_NOT_FOR_STUDENTS_RE = re.compile(
    # The lookahead keeps the time linear for a part that repeats "news" many times.
    r"/(?:(?=[a-z-]*news)[a-z-]*+|friday-email|stories|archives?|people|directory|bios?|media|press|"
    # The staff page of an office says whom students can contact.
    r"[a-z-]*faculty|(?<!/about/)(?<!/contact/)[a-z-]*staff|hr|finance|procurement[a-z]*|leadership|"
    r"alumni|engage|giving|donors?|employers?|vendors?|brand|marketing[a-z-]*)"
    r"(?:[/.]|$)",
    re.IGNORECASE,
)
# The home pages of CMU's schools and departments, from its A-Z index.
# The addresses of a department's pages start with the address of its home page.
_DEPARTMENTS: dict[str, list[str]] = json.loads(
    Path(__file__).with_name("departments.json").read_text(encoding="utf-8")
)
# Student offices from the same index of which pages.json has less than 5% of the pages, so that they would be read last. They work like departments.
_OFFICES: list[str] = json.loads(
    Path(__file__).with_name("offices.json").read_text(encoding="utf-8")
)
# Maximum number of pages from one department or office, and how many links deep to look.
_MAX_DEPARTMENT_PAGES = 80
_DEPARTMENT_DEPTH = 4
# Words in the addresses of pages about studying at a department. They are read first.
_PROGRAM_RE = re.compile(
    r"academic|education|"
    r"major|minor|undergrad|graduate|master|ph-?d|doctor|program|degree|curricul|"
    r"course|require|admission|apply|deadline|fee|tuition|fund|financial|advis|form|"
    r"polic|handbook|facilit|contact|faq|student|concentration|certificate|thesis",
    re.IGNORECASE,
)
# A course number in an address. Bark has a tool that looks up single courses, so their pages are not read first.
_COURSE_NUMBER_RE = re.compile(r"(?<!\d)\d{2}-?\d{3}(?!\d)")
# Parts of a path that mark events and people on the site of a department.
_NOT_ABOUT_STUDYING_RE = re.compile(
    r"/(?:(?:[a-z]+-)?events?|blog|works|spotlights?|profiles?|our-people|persons?|"
    r"team|filter|fellows-and-alumni|success-stories|case-studies|magazine|"
    r"20[0-2]\d)(?:[/.-]|$)",
    re.IGNORECASE,
)
# Parts of a path that mark research, unless they follow a part for students, as in "undergraduate/research-opportunities".
_RESEARCH_RE = re.compile(
    r"/(?:research|labs?|publications?|projects?|awards?|seminars?|calendar|jobs)"
    r"(?:[/.-]|$)",
    re.IGNORECASE,
)
_FOR_STUDENTS_RE = re.compile(
    r"student|undergrad|graduate|academic|education|course|admission|funding",
    re.IGNORECASE,
)
# Sections of the website in which the index has at least this share of the pages are read first. In the same sample, 70% of their pages were for students, compared with
# 40% in other sections.
_MIN_INDEXED_SHARE = 0.05


def address_key(url: str) -> str:
    """Return a form of an address that ignores differences with no effect.

    These are the scheme, `www.`, the fragment, `index.html`, `index.php`, a final
    slash, and whether spaces are encoded.
    """
    address = url.strip().split("#")[0].replace("%20", " ")
    address = re.sub(r"^https?://(www\.)?", "", address, flags=re.IGNORECASE)
    address = re.sub(r"/index(\.|%2e)php(?=/|$)", "", address, flags=re.IGNORECASE)
    return address.removesuffix("index.html").rstrip("/")


def _site(url: str) -> str:
    """Return the host of an address."""
    return urlsplit(url).netloc.lower()


def _site_section(key: str) -> str:
    """Return the part of the CMU website that an address belongs to."""
    return "/".join(key.split("?")[0].split("/")[:2])


def _department_of(url: str, departments: Iterable[str]) -> str | None:
    """Return the department that an address belongs to, by its key."""
    key = address_key(url).split("?")[0]
    while key:
        if key in departments:
            return key
        key = key.rpartition("/")[0]
    return None


def _path_within_site(url: str, sites: Iterable[str]) -> str:
    """Return the path of an address after the address of its department or office."""
    site = _department_of(url, sites)
    if site is None:
        return urlsplit(url).path
    return address_key(url).split("?")[0].removeprefix(site)


def _is_about_studying(url: str) -> bool:
    """Return whether the address of a department's page names a program or a service."""
    path = urlsplit(url).path
    return bool(_PROGRAM_RE.search(path)) and not (
        _COURSE_NUMBER_RE.search(path) or _mentions_research(url)
    )


def _path_length(url: str) -> tuple[bool, int]:
    """Return how deep a page is in its site. Filtered and later lists come last."""
    path, _, query = address_key(url).partition("?")
    return bool(query), path.count("/")


def _mentions_research(url: str) -> bool:
    """Return whether an address has a part that marks research or awards."""
    return bool(_RESEARCH_RE.search(urlsplit(url).path))


def _is_about_research(path: str) -> bool:
    """Return whether a path leads to research that is not presented to students."""
    found = _RESEARCH_RE.search(path)
    return bool(found) and not _FOR_STUDENTS_RE.search(path[: found.start()])


def _new_pages(
    links: Iterable[str], known: set[str], sites: Iterable[str] = ()
) -> list[str]:
    """Return the links to unknown CMU pages for students, and mark them as known.

    `sites` are the keys of departments and offices. Their own address may contain a
    word that is skipped elsewhere, such as "bio" for Biological Sciences.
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
            and not _UNSUITABLE_RE.search(link)
            and not _NOT_FOR_STUDENTS_RE.search(_path_within_site(link, sites))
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


class _Departments:
    """Choose the pages to read from each department and office, within a limit."""

    def __init__(self) -> None:
        # Home pages by their key, which every page of the department starts with.
        self._offices = {address_key(url): url for url in _OFFICES}
        self.home_pages = self._offices | {
            address_key(url): url for school in _DEPARTMENTS.values() for url in school
        }
        # Links that have not been read yet, and the number of pages read so far.
        self._waiting: dict[str, list[str]] = {name: [] for name in self.home_pages}
        self._read: Counter[str] = Counter()

    def set_aside(self, urls: Iterable[str]) -> list[str]:
        """Keep the pages of departments for later, and return the other addresses."""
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
        """Return the pages to read next from the given departments."""
        chosen: list[str] = []
        for name in names:
            waiting = self._waiting[name]
            pages = [
                url
                for url in waiting
                if address_key(url) in self.home_pages or _is_about_studying(url)
            ]
            # Pages closer to the home page are more general, so they come first.
            pages.sort(key=_path_length)
            # Other pages use only the room that is left at the end, research last.
            if depth == _DEPARTMENT_DEPTH - 1:
                others = [url for url in waiting if url not in pages]
                others.sort(
                    key=lambda url: (_mentions_research(url), _path_length(url))
                )
                pages += others
            pages = pages[: _MAX_DEPARTMENT_PAGES - self._read[name]]
            self._waiting[name] = [url for url in waiting if url not in pages]
            chosen += pages
        return chosen

    def count(self, urls: Iterable[str]) -> None:
        """Count the pages that were read. Broken links do not use up the limit."""
        names = (_department_of(url, self.home_pages) for url in urls)
        self._read.update(name for name in names if name)


class _Crawl:
    """Read the pages that the indexed pages lead to, in stages.

    Sites that ask for a delay between requests are read at the same time as the
    others, because most of that time is spent waiting.
    """

    def __init__(self, indexed: Iterable[str], links: Iterable[str]) -> None:
        self._links = links
        self._known = {address_key(url) for url in indexed}
        self._indexed_pages = Counter(_site_section(key) for key in self._known)
        # Several addresses can redirect to the same page, which may be an indexed one.
        self._read = set(self._known)
        self._departments = _Departments()
        # Pages outside the departments that are further away than the other pages.
        self._others: list[str] = []
        self._delays: dict[str, float] = {}
        # The pages on sites with a delay that each level of the other sites leads to.
        loop = asyncio.get_running_loop()
        self._slow: list[asyncio.Future[list[str]]] = [
            loop.create_future() for _ in range(_LINK_DEPTH)
        ]

    def _unread(self, pages: dict[str, LivePage]) -> dict[str, LivePage]:
        """Return the pages that no other address has led to."""
        new: dict[str, LivePage] = {}
        for url, page in pages.items():
            # A suitable address can redirect to an unsuitable one.
            if address_key(page.url) not in self._read and not (
                _UNSUITABLE_RE.search(page.url)
            ):
                self._read.add(address_key(page.url))
                new[url] = page
        return new

    def _follow(self, links: Iterable[str]) -> list[str]:
        """Return the new addresses, without those that belong to a department."""
        sites = self._departments.home_pages
        return self._departments.set_aside(_new_pages(links, self._known, sites))

    def _most_indexed_first(
        self, urls: list[str], *, skip_others: bool = False
    ) -> list[str]:
        """Sort addresses by how much of their section is indexed.

        With `skip_others`, leave out sections of which too little is indexed.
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
        """Find the departments whose sites ask for a delay."""
        homes = self._departments.home_pages
        self._follow(homes.values())
        _, self._delays = await _allowed_pages(list(homes.values()))

    def _department_names(self, *, slow: bool) -> list[str]:
        """Return the departments whose sites ask for a delay, or the others."""
        homes = self._departments.home_pages.items()
        return [name for name, url in homes if (_site(url) in self._delays) == slow]

    async def quick_sites(self) -> AsyncGenerator[dict[str, LivePage]]:
        """Read the sites without a delay, and the departments after the others."""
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
        """Read the pages of departments without a delay that were found so far."""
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
        """Read the sites with a delay, which limits the number of pages."""
        names = self._department_names(slow=True)
        # Links within these sites, which are followed as far as those of other sites.
        linked: list[str] = []
        for depth in range(_DEPARTMENT_DEPTH):
            urls = [*await self._slow[depth], *linked] if depth < _LINK_DEPTH else []
            urls += self._departments.next_pages(names, depth)
            urls, _ = await _allowed_pages(urls)
            pages = await _read_pages(urls, self._delays)
            self._departments.count(pages)
            links = [link for page in pages.values() for link in page.links]
            others = self._follow(links)
            linked = [url for url in others if _site(url) in self._delays]
            self._others += [url for url in others if _site(url) not in self._delays]
            yield self._unread(pages)

    async def other_pages(self) -> dict[str, LivePage]:
        """Read the pages that are further away, in sections for students."""
        urls = self._most_indexed_first(self._others, skip_others=True)
        urls, _ = await _allowed_pages(urls[:_MAX_OTHER_PAGES])
        urls = [url for url in urls if _site(url) not in self._delays]
        return self._unread(await _read_pages(urls, {}))


async def _as_they_come(
    *streams: AsyncIterator[dict[str, LivePage]],
) -> AsyncGenerator[dict[str, LivePage]]:
    """Yield the stages of several streams in the order in which they finish."""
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
    """Yield the CMU pages that the indexed pages lead to, by the linked address.

    The pages come in stages, so that most of them can be used early.

    `links` are the links of the indexed pages, including their menus. The indexed
    pages were chosen for students, so the sections of the website that they cover
    most completely are read first.
    """
    crawl = _Crawl(indexed, links)
    await crawl.prepare()
    stages = _as_they_come(crawl.quick_sites(), crawl.slow_sites())
    async with contextlib.aclosing(stages):
        async for pages in stages:
            yield pages
    # The slow sites can link to departments that were finished before.
    async for pages in crawl.quick_departments():
        yield pages
    yield await crawl.other_pages()
