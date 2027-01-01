"""Extract readable sections from web pages and Markdown files."""

import re
from dataclasses import dataclass, field
from datetime import date
from html.parser import HTMLParser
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

# Passages are about this long, so that a few of them fit in a prompt.
PASSAGE_MAX_CHARS = 1_500
# Shorter sections are joined with the next one.
_PASSAGE_MIN_CHARS = 300


@dataclass
class Section:
    """Text under one heading."""

    heading: str
    text: str
    # What a question is compared with, if it is not the heading and the text.
    # A section with a topic stays in one passage, even if it is long.
    topic: str = ""


@dataclass
class _PageParser(HTMLParser):
    """Collect the title, headings, and visible text of an HTML page."""

    url: str
    title: str = ""
    sections: list[Section] = field(default_factory=lambda: [Section("", "")])

    def __post_init__(self) -> None:
        super().__init__(convert_charrefs=True)
        # The element being skipped and how many of the same kind are open.
        # Counting only that kind tolerates missing end tags inside it.
        self._skipped_tag = ""
        self._skip_depth = 0
        self._link = ""
        self._heading = False
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip_depth:
            self._skip_depth += tag == self._skipped_tag
        elif tag in _SKIPPED_TAGS:
            self._skipped_tag = tag
            self._skip_depth = 1
        elif tag == "title":
            self._in_title = True
        elif tag in _HEADING_TAGS:
            # A link around a heading would be split between two sections.
            self._link = ""
            self.sections[-1].text = self.sections[-1].text.removesuffix("[")
            self.sections.append(Section("", ""))
            self._heading = True
        elif tag == "table":
            self._start_table_or_text()
        elif tag in ("td", "th"):
            self._add(" | ")
        elif tag == "a":
            self._open_link(dict(attrs).get("href") or "")
        elif tag in _BLOCK_TAGS:
            self._add("\n- " if tag == "li" else "\n")

    def handle_endtag(self, tag: str) -> None:
        if self._skip_depth:
            self._skip_depth -= tag == self._skipped_tag
        elif tag == "title":
            self._in_title = False
        elif tag == "a" and self._link:
            self._add(f"]({self._link})")
            self._link = ""
        elif tag in _HEADING_TAGS:
            self._heading = False
        elif tag == "table":
            self._start_table_or_text()

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            self._add(data)

    def _start_table_or_text(self) -> None:
        """Start a section at each edge of a table, under the same heading.

        A table then becomes its own passage. Rows that are separated from the
        header row would be misread, for example as the hours of another day.
        """
        self.sections.append(Section(self.sections[-1].heading, ""))

    def _open_link(self, href: str) -> None:
        """Start a Markdown link, so that answers can point to forms and portals."""
        target = urljoin(self.url, href.strip())
        if self._heading or self._link or not target.startswith("http"):
            return
        # A link within the same page adds nothing to its text.
        if href.startswith("#"):
            return
        self._link = target
        self._add("[")

    def _add(self, text: str) -> None:
        section = self.sections[-1]
        if self._heading:
            section.heading += text
        else:
            section.text += text


def _tidy(text: str) -> str:
    """Collapse repeated spaces, blank lines, empty links, and empty list items."""
    # Links around images have no text.
    text = re.sub(r"\[\s*\]\([^)\s]*\)", "", text)
    text = re.sub(
        r"\[\s*([^\[\]]*?)\s*\]\(", lambda m: f"[{' '.join(m[1].split())}](", text
    )
    lines = (re.sub(r"[\s|]*\|[\s|]*", " | ", line) for line in text.splitlines())
    cleaned = (re.sub(r"\s+", " ", line).strip(" |") for line in lines)
    return "\n".join(line for line in cleaned if line not in ("", "-"))


def parse_html(html: str, url: str) -> tuple[str, list[Section]]:
    """Return the title and the sections of the HTML page at `url`."""
    parser = _PageParser(url)
    parser.feed(html)
    parser.close()
    sections = [Section(_tidy(s.heading), _tidy(s.text)) for s in parser.sections]
    return " ".join(parser.title.split()), sections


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


def _split_long(text: str) -> list[str]:
    """Split text at line breaks into parts of at most PASSAGE_MAX_CHARS."""
    parts = [""]
    for line in text.split("\n"):
        # A single line can be longer than a passage.
        for start in range(0, max(len(line), 1), PASSAGE_MAX_CHARS):
            piece = line[start : start + PASSAGE_MAX_CHARS]
            if len(parts[-1]) + len(piece) + 1 > PASSAGE_MAX_CHARS:
                parts.append("")
            parts[-1] += piece + "\n"
    return [part.strip() for part in parts if part.strip()]


def to_passages(sections: list[Section]) -> list[Section]:
    """Join short sections and split long ones into passages for the index."""
    passages: list[Section] = []
    for section in sections:
        if section.topic:
            passages.append(section)
            continue
        if not section.text:
            continue
        for text in _split_long(section.text):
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
    """Return the semester of a date, with classes starting in January, May, and August."""
    if day < date(day.year, 5, 17):
        return f"Spring {day.year}"
    return f"{'Summer' if day < date(day.year, 8, 16) else 'Fall'} {day.year}"


def parse_calendar(calendar: str) -> list[Section]:
    """Return one section per event of an iCalendar file, each with the full calendar.

    Semesters have events with the same names, such as the drop deadline. A
    question about one matches its event, and the full calendar then shows which
    semester each date belongs to.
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
