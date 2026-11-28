"""HTTP layer.

`app` is the ASGI application, and `main` is the console script entry point
that runs it with uvicorn. Route handlers are in routes/, and their shared
checks are in deps.py.
"""

from .server import app, main

__all__ = ["app", "main"]
