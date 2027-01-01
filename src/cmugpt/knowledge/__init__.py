"""Search over the student guide and official CMU pages.

Submodules: extract (text of web pages and calendars), index (reading, embedding,
and searching the pages), and tool (the tools and the search before the first
reply). pages.json lists the official pages.
"""

from .index import page_index, start_indexing, stop_indexing
from .tool import SEARCH_PAGES_TOOL_NAME, build_page_tools, find_passages

__all__ = [
    "SEARCH_PAGES_TOOL_NAME",
    "build_page_tools",
    "find_passages",
    "page_index",
    "start_indexing",
    "stop_indexing",
]
