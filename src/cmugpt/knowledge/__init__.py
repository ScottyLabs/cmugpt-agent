"""Semantic search over the student guide and official CMU pages.

`extract` parses pages and calendars, `index` builds and searches the passage
index, and `tool` provides pre-response retrieval and model-callable search
tools. pages.json lists the official pages.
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
