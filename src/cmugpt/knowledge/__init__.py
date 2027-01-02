"""Search over the student guide and CMU pages.

`extract` parses pages and calendars, `links` crawls linked pages, `live` fetches single
pages, `keywords` provides BM25 search, and `index` builds and searches the index. `tool`
provides pre-response retrieval and the model-callable tools. pages.json lists the
official pages, and departments.json and offices.json list the websites to crawl.
"""

from .index import page_index, start_indexing, stop_indexing
from .live import PageReadError
from .tool import SEARCH_PAGES_TOOL_NAME, PageLookup

__all__ = [
    "PageLookup",
    "PageReadError",
    "SEARCH_PAGES_TOOL_NAME",
    "page_index",
    "start_indexing",
    "stop_indexing",
]
