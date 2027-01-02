"""Semantic search over the student guide and official CMU pages.

`extract` parses pages and calendars, `index` builds and searches the passage
index, `live` reads pages outside the index, and `tool` provides pre-response
retrieval and the model-callable tools. pages.json lists the official pages.
"""

from .index import page_index, start_indexing, stop_indexing
from .live import PageReadError
from .tool import SEARCH_PAGES_TOOL_NAME, build_page_tools, find_passages

__all__ = [
    "PageReadError",
    "SEARCH_PAGES_TOOL_NAME",
    "build_page_tools",
    "find_passages",
    "page_index",
    "start_indexing",
    "stop_indexing",
]
