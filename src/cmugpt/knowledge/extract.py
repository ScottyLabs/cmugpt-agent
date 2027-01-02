"""Extract sections of text from web pages, Markdown files, and calendars."""

import re
from dataclasses import dataclass, field
from datetime import date
from html.parser import HTMLParser
from itertools import pairwise
from typing import NamedTuple
from urllib.parse import urljoin

# Elements whose text is not part of the page's content.
_SKIPPED_TAGS = frozenset(
    [
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "nav",
        "header",
        "footer",
        "form",
        "button",
        "select",
        "iframe",
    ]
)
# Elements that start a new line of text.
_BLOCK_TAGS = frozenset(
    [
        "p",
        "div",
        "section",
        "article",
        "li",
        "tr",
        "ul",
        "ol",
        "dl",
        "dt",
        "dd",
        "br",
        "blockquote",
        "pre",
    ]
)
_HEADING_TAGS = frozenset(("h1", "h2", "h3", "h4"))

# Maximum passage length. Several passages of this size fit in a prompt.
PASSAGE_MAX_CHARS = 1_500
# Shorter sections are joined with the next one.
_PASSAGE_MIN_CHARS = 300
# Longer URLs are ignored. Filtering many of them would block the event loop.
_MAX_LINK_CHARS = 2_000
# Limits for malformed or hostile pages. Each table repeats the heading above it, so many tables under a long heading would otherwise take quadratic time and memory. The largest values in about 5,600 CMU pages were 688 characters and 367 sections.
_MAX_HEADING_CHARS = 1_000
_MAX_SECTIONS = 2_000
# The title is part of every prompt and embedding request that uses the page.
_MAX_TITLE_CHARS = 300


@dataclass
class Section:
    """Text under one heading."""

    heading: str
    text: str
    # Optional text used for embedding instead of the heading and body.
    # A section with a topic stays in one passage, even if it is long.
    topic: str = ""


class ParsedPage(NamedTuple):
    """The content of an HTML page."""

    title: str
    sections: list[Section]
    # URLs extracted from the page, including links in excluded navigation elements.
    links: list[str]


@dataclass
class _PageParser(HTMLParser):
    """Collect the title, headings, visible text, and links of an HTML page."""

    url: str
    title_parts: list[str] = field(default_factory=list)
    sections: list[Section] = field(default_factory=lambda: [Section("", "")])
    # Preserve link order while removing duplicates.
    links: dict[str, None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__init__(convert_charrefs=True)
        # The element being skipped and how many of the same kind are open.
        # Counting only that kind tolerates missing end tags inside it.
        self._skipped_tag = ""
        self._skip_depth = 0
        self._link = ""
        self._heading = False
        self._in_title = False
        # Text to add to the current section. Joining the pieces once avoids quadratic string concatenation.
        self._pieces: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        target = self._target(dict(attrs).get("href")) if tag == "a" else ""
        if target:
            self.links[target.split("#")[0]] = None
        if self._skip_depth:
            self._skip_depth += tag == self._skipped_tag
        elif tag in _SKIPPED_TAGS:
            self._skipped_tag = tag
            self._skip_depth = 1
        elif tag == "title":
            self._in_title = True
        elif tag in _HEADING_TAGS and len(self.sections) < _MAX_SECTIONS:
            # A link around a heading would be split between two sections.
            self._link = ""
            self._end_text()
            self.sections[-1].text = self.sections[-1].text.removesuffix("[")
            self.sections.append(Section("", ""))
            self._heading = True
        elif tag == "table":
            self._start_table_or_text()
        elif tag in ("td", "th"):
            self._add(" | ")
        elif tag == "a":
            self._open_link(target)
        elif tag in _BLOCK_TAGS or tag in _HEADING_TAGS:
            self._add("\n- " if tag == "li" else "\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            self._skip_depth -= tag == self._skipped_tag
        elif tag == "title":
            self._in_title = False
        elif tag == "a" and self._link:
            self._add(f"]({self._link})")
            self._link = ""
        elif tag in _HEADING_TAGS and self._heading:
            self._end_text()
            self._heading = False
        elif tag == "table":
            self._start_table_or_text()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif not self._skip_depth:
            self._add(data)

    def _start_table_or_text(self) -> None:
        """Keep tables in separate sections under the current heading.

        This helps keep header rows with their data, which preserves context such as
        the day that each column of opening hours applies to.
        """
        if len(self.sections) >= _MAX_SECTIONS:
            self._add("\n")
            return
        self._end_text()
        self.sections.append(Section(self.sections[-1].heading, ""))

    def _target(self, href: str | None) -> str:
        """Return the absolute URL of a link to another page, or an empty string."""
        # A link within the same page adds nothing to its text.
        if not href or href.startswith("#"):
            return ""
        try:
            target = urljoin(self.url, href.strip())
        except ValueError:
            return ""
        # Brackets would end the Markdown link early.
        target = target.replace("[", "%5B").replace("]", "%5D")
        is_usable = target.startswith("http") and len(target) <= _MAX_LINK_CHARS
        return target if is_usable else ""

    def _open_link(self, target: str) -> None:
        """Start a Markdown link, so that answers can point to forms and portals."""
        if target and not self._heading and not self._link:
            self._link = target
            self._add("[")

    def _add(self, text: str) -> None:
        self._pieces.append(text)

    def _end_text(self) -> None:
        """Move the collected text to the heading or the body of the section."""
        text = "".join(self._pieces)
        self._pieces.clear()
        if self._heading:
            heading = _collapse_space(self.sections[-1].heading + text)
            self.sections[-1].heading = heading[:_MAX_HEADING_CHARS]
        else:
            self.sections[-1].text += text

    def close(self) -> None:
        """Finish parsing, and add any remaining text."""
        super().close()
        self._end_text()


def _collapse_space(text: str) -> str:
    """Collapse each run of whitespace to a line break if it has one, or to a space."""
    return re.sub(r"\s+", lambda m: " " if m[0].splitlines() == [m[0]] else "\n", text)


def _tidy(text: str) -> str:
    """Collapse repeated spaces, blank lines, empty links, and empty list items."""
    # The patterns below take quadratic time or worse on long runs of whitespace.
    text = _collapse_space(text)
    # Remove links without text, such as those around images. Ending each URL at the next bracket avoids quadratic matching on malformed markup.
    text = re.sub(r"\[\s*\]\([^)\s\[]*\)", "", text)
    text = re.sub(
        r"\[\s*([^\[\]]*?)\s*\]\(", lambda m: f"[{' '.join(m[1].split())}](", text
    )
    lines = (re.sub(r"[\s|]*\|[\s|]*", " | ", line) for line in text.splitlines())
    cleaned = (re.sub(r"\s+", " ", line).strip(" |") for line in lines)
    return "\n".join(line for line in cleaned if line not in ("", "-"))


def parse_html(html: str, url: str) -> ParsedPage:
    """Return the title, the sections, and the links of the HTML page at `url`."""
    parser = _PageParser(url)
    # PostgreSQL cannot store NUL characters, which a few pages contain.
    parser.feed(html.replace("\0", ""))
    parser.close()
    sections = [Section(_tidy(s.heading), _tidy(s.text)) for s in parser.sections]
    title = " ".join("".join(parser.title_parts).split())[:_MAX_TITLE_CHARS]
    return ParsedPage(title, sections, list(parser.links))


def parse_markdown(markdown: str) -> list[Section]:
    """Return the sections of a Markdown or MDX file."""
    # Remove the front matter, the imports, and the component tags.
    markdown = re.sub(r"\A---\n.*?\n---\n", "", markdown, flags=re.DOTALL)
    markdown = re.sub(r"(?m)^import .*$", "", markdown)
    markdown = re.sub(r"</?[A-Za-z][^<>]*>", "", markdown)
    sections = []
    for part in re.split(r"(?m)^(?=#{1,4} )", markdown):
        first, _, rest = part.partition("\n")
        if first.startswith("#"):
            sections.append(Section(first.strip("# "), rest.strip()))
        else:
            sections.append(Section("", part.strip()))
    return sections


def split_spans(text: str, max_chars: int) -> list[tuple[int, int]]:
    """Return character offsets for length-limited text chunks.

    Chunks end at line breaks. Only a line that exceeds the limit is split.
    """
    breaks = [0]
    line_start = 0
    for line in text.split("\n"):
        for offset in range(0, max(len(line), 1), max_chars):
            start = line_start + offset
            end = min(start + max_chars, line_start + len(line))
            if end - breaks[-1] + 1 > max_chars:
                breaks.append(start)
        line_start += len(line) + 1
    spans: list[tuple[int, int]] = []
    for start, end in pairwise([*breaks, len(text)]):
        part = text[start:end]
        # Exclude surrounding whitespace from the chunk.
        start += len(part) - len(part.lstrip())
        if length := len(part.strip()):
            spans.append((start, start + length))
    return spans


def split_text(text: str, max_chars: int = PASSAGE_MAX_CHARS) -> list[str]:
    """Split text at line breaks into length-limited chunks."""
    return [text[start:end] for start, end in split_spans(text, max_chars)]


def to_passages(sections: list[Section]) -> list[Section]:
    """Join short sections and split long ones into passages for the index."""
    passages: list[Section] = []
    for section in sections:
        if section.topic:
            passages.append(section)
            continue
        if not section.text:
            continue
        for text in split_text(section.text):
            last = passages[-1] if passages else None
            if (
                last is not None
                and len(last.text) < _PASSAGE_MIN_CHARS
                and len(last.text) + len(text) < PASSAGE_MAX_CHARS
            ):
                heading = f"{section.heading}\n" if section.heading else ""
                last.text += f"\n{heading}{text}"
            else:
                passages.append(Section(section.heading, text))
    return passages


def _unfold_calendar(calendar: str) -> list[dict[str, str]]:
    """Return the properties of each event in an iCalendar file."""
    events: list[dict[str, str]] = []
    # A line that starts with a space continues the previous line.
    for line in re.sub(r"\r?\n[ \t]", "", calendar).splitlines():
        if line == "BEGIN:VEVENT":
            events.append({})
        elif events:
            name, _, value = line.partition(":")
            # Drop parameters such as `;VALUE=DATE` from the property name.
            events[-1].setdefault(name.split(";")[0], re.sub(r"\\(.)", r"\1", value))
    return events


def _format_days(first: date, last: date) -> str:
    """Return one day or a range, with the weekday and year."""
    start = f"{first:%a, %b %-d, %Y}"
    return start if first == last else f"{start} to {last:%a, %b %-d, %Y}"


def _semester(day: date) -> str:
    """Return the semester of a date, based on approximate start dates."""
    if day < date(day.year, 5, 17):
        return f"Spring {day.year}"
    return f"{'Summer' if day < date(day.year, 8, 16) else 'Fall'} {day.year}"


def parse_calendar(calendar: str) -> list[Section]:
    """Build a section for each calendar event with the full calendar as context.

    Different semesters have events with the same name, such as the drop
    deadline. Each event is embedded separately, and the full calendar shows
    which semester a date belongs to.
    """
    days: dict[str, list[date]] = {}
    for event in _unfold_calendar(calendar):
        start = event.get("DTSTART", "")[:8]
        if event.get("SUMMARY") and re.fullmatch(r"\d{8}", start):
            day = date(int(start[:4]), int(start[4:6]), int(start[6:]))
            days.setdefault(event["SUMMARY"], []).append(day)
    # Join consecutive days with the same name, such as the days of spring break.
    spans: list[tuple[date, date, str]] = []
    for name, dates in days.items():
        for day in sorted(set(dates)):
            if spans and spans[-1][2] == name and (day - spans[-1][1]).days == 1:
                spans[-1] = (spans[-1][0], day, name)
            else:
                spans.append((day, day, name))
    semesters: dict[str, list[str]] = {}
    for first, last, name in sorted(spans):
        line = f"{_format_days(first, last)}: {name}"
        semesters.setdefault(_semester(first), []).append(line)
    text = "\n\n".join(
        "\n".join([f"{semester} semester", *(f"- {line}" for line in lines)])
        for semester, lines in semesters.items()
    )
    return [
        Section("", text, topic=f"{semester}: {line}")
        for semester, lines in semesters.items()
        for line in lines
    ]
