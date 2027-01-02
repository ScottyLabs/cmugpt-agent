"""Process-wide LangGraph store for user memory.

The store uses PostgreSQL with pgvector when DATABASE_URL is set and an
in-memory store otherwise. This module manages the store's lifecycle and
readiness check. It also provides `search`, the shared read path for the other
memory modules.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import UTC, datetime
from typing import Any, cast

from langchain_openai import OpenAIEmbeddings
from langgraph.store.base import BaseStore, IndexConfig, SearchItem
from langgraph.store.memory import InMemoryStore

from ..settings import get_settings

logger = logging.getLogger(__name__)

FACTS = "facts"
# Legacy namespace for raw chat turns.
# Nothing writes to it, but clear_memory still deletes its contents.
EPISODES = "episodes"

# user_id is the namespace key that isolates each user's memory.
# The PostgreSQL store joins namespace parts with "." and matches prefixes with LIKE.
# Excluding "." keeps one user's prefix search from matching another user's namespace.
# LangGraph escapes the LIKE wildcards "%" and "_", and the allowlist excludes them too.
# is_valid_user_id uses fullmatch because "$" also matches before a trailing newline.
_USER_ID_RE = re.compile(r"[A-Za-z0-9@:+=~-]{1,128}")


def is_valid_user_id(user_id: str | None) -> bool:
    """Return whether ``user_id`` is safe to use as a memory namespace key."""
    return bool(user_id) and bool(_USER_ID_RE.fullmatch(user_id))


# PostgreSQL connection pool size.
# Without a pool, LangGraph runs every memory operation on a single connection.
_PG_POOL_MIN = 1
_PG_POOL_MAX = 10
# Maximum time to wait for a connection from the pool, in seconds.
# The default of 30 seconds would stall every answer while the database is down.
_PG_POOL_TIMEOUT_SECONDS = 3.0
# Advisory lock key that serializes store setup across worker processes.
_PG_SETUP_LOCK_ID = 4848217165257290356

# Schema that holds the memory tables.
_PG_SCHEMA = "agent_memory"

# Embedding model settings.
# The halfvec type is required to index 3,072 dimensions (see _index_config).
_EMBED_DIMS = 3072
_EMBED_MODEL = "text-embedding-3-large"
_PG_VECTOR_TYPE = "halfvec"
# Maximum time for one embedding request, in seconds.
_EMBED_TIMEOUT_SECONDS = 5.0


def _embeddings() -> OpenAIEmbeddings | None:
    """Return the embedding model for semantic search, or None without OPENAI_API_KEY.

    Without embeddings, the store lists facts in storage order instead of
    ranking them by similarity.
    """
    settings = get_settings()
    if not settings.openai_api_key:
        return None
    return OpenAIEmbeddings(
        model=_EMBED_MODEL,
        dimensions=_EMBED_DIMS,
        base_url=settings.openai_base_url or None,
        timeout=_EMBED_TIMEOUT_SECONDS,
        max_retries=1,
    )


def _index_config() -> IndexConfig | None:
    """Return the vector index configuration, or None without embeddings."""
    embeddings = _embeddings()
    if embeddings is None:
        return None
    return cast(
        IndexConfig,
        {
            "dims": _EMBED_DIMS,
            "embed": embeddings,
            "fields": ["text"],
            # pgvector's HNSW index supports 2,000 dimensions for vector.
            # It supports 4,000 for halfvec, and the model produces 3,072.
            "ann_index_config": {
                "kind": "hnsw",
                "vector_type": _PG_VECTOR_TYPE,
            },
        },
    )


_store: BaseStore | None = None
_pg_cm: Any = None
_store_lock = asyncio.Lock()


async def setup_store() -> BaseStore:
    """Create the process-wide memory store, or return it if it already exists.

    Use PostgreSQL when ``DATABASE_URL`` is set and an in-memory store
    otherwise. Concurrent calls are safe.
    """
    global _store, _pg_cm
    async with _store_lock:
        cached = _store
        if cached is not None:
            return cached
        index = _index_config()
        db_url = get_settings().database_url
        store: BaseStore
        if db_url:
            try:
                from langgraph.store.postgres import AsyncPostgresStore
            except ImportError as exc:  # pragma: no cover - optional extra
                raise RuntimeError(
                    "DATABASE_URL is set but the Postgres store is not "
                    "installed. Add 'langgraph-checkpoint-postgres' and "
                    "'psycopg[binary]' to the project dependencies."
                ) from exc
            # Open the PostgreSQL store and run its migrations.
            # Close the store again if setup fails.
            _pg_cm = AsyncPostgresStore.from_conn_string(
                _conn_string(db_url),
                # The index config has PostgreSQL-specific keys.
                # IndexConfig does not declare them, hence the cast.
                index=cast(Any, index),
                pool_config=cast(
                    Any,
                    {
                        "min_size": _PG_POOL_MIN,
                        "max_size": _PG_POOL_MAX,
                        "timeout": _PG_POOL_TIMEOUT_SECONDS,
                    },
                ),
            )
            pg_store = await _pg_cm.__aenter__()
            try:
                await _setup_postgres_store(pg_store, db_url)
                await _verify_postgres_vector_dimensions(pg_store)
            except BaseException as exc:
                await _pg_cm.__aexit__(type(exc), exc, exc.__traceback__)
                _pg_cm = None
                raise
            store = pg_store
        else:
            store = InMemoryStore(index=index)
        _store = store
        return store


async def ensure_store() -> BaseStore:
    """Return the store, creating it if the app lifespan has not run."""
    return _store if _store is not None else await setup_store()


def database_pool() -> Any:
    """Return the PostgreSQL connection pool, or None without a database.

    The usage limit and the page index use the same pool as the memory store.
    """
    return getattr(_store, "conn", None) if _pg_cm is not None else None


async def close_store() -> None:
    """Close the store and its PostgreSQL connection pool."""
    global _store, _pg_cm
    async with _store_lock:
        if _pg_cm is not None:
            await _pg_cm.__aexit__(None, None, None)
        _pg_cm = None
        _store = None


def store_status() -> dict[str, Any]:
    """Describe the memory backend for the health endpoint without querying it.

    Before the store is created, report the backend that the configuration
    selects.
    """
    settings = get_settings()
    # Report the active backend, or the configured backend before initialization.
    if _store is not None:
        backend = "postgres" if _pg_cm is not None else "in-memory"
        initialized = True
    else:
        backend = "postgres" if settings.database_url else "in-memory"
        initialized = False
    return {
        "backend": backend,
        "initialized": initialized,
        "semantic_search": (
            has_index(_store) if _store is not None else bool(settings.openai_api_key)
        ),
        "embedding_model": _EMBED_MODEL if settings.openai_api_key else None,
    }


async def _verify_postgres_vector_dimensions(store: Any) -> None:
    """Check that the existing vector column matches the embedding model.

    Raise RuntimeError on a mismatch. Changing the embedding model does not
    migrate the column, so a mismatch would surface on the first embedding
    write.
    """
    if not has_index(store):
        return
    pool = getattr(store, "conn", None)
    if pool is None or not callable(getattr(pool, "connection", None)):
        return
    # Read the type of the existing embedding column.
    async with cast(Any, pool).connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
                SELECT format_type(a.atttypid, a.atttypmod) AS vector_type
                FROM pg_attribute AS a
                JOIN pg_class AS c ON c.oid = a.attrelid
                WHERE c.relname = 'store_vectors'
                  AND a.attname = 'embedding'
                  AND a.attnum > 0
                  AND NOT a.attisdropped
                """
        )
        row = await cur.fetchone()
    if isinstance(row, dict):
        actual = str(row.get("vector_type", ""))
    else:
        actual = str(row[0]) if row else ""
    # Compare it with the type the embedding model requires.
    expected = f"{_PG_VECTOR_TYPE}({_EMBED_DIMS})"
    if actual and actual != expected:
        raise RuntimeError(
            "The existing memory vector index uses "
            f"{actual}, but {_EMBED_MODEL} requires {expected}. Rebuild the "
            "store_vectors/vector_migrations tables and re-index existing "
            "memory before starting the agent."
        )


def _conn_string(db_url: str) -> str:
    """Add the text encoding and the memory schema to the connection string.

    Keep the values that the URL already sets.
    """
    defaults = {
        # Without this, a database with the SQL_ASCII encoding returns text as bytes.
        "client_encoding": "utf8",
        "options": f"-csearch_path%3D{_PG_SCHEMA},public",
    }
    for name, value in defaults.items():
        if f"{name}=" not in db_url:
            separator = "&" if "?" in db_url else "?"
            db_url = f"{db_url}{separator}{name}={value}"
    return db_url


async def _setup_postgres_store(store: Any, db_url: str) -> None:
    """Create the memory schema and run LangGraph's migrations.

    An advisory lock serializes the migrations across worker processes.
    """
    from psycopg import AsyncConnection

    # Use a dedicated connection for the advisory lock.
    # Taking one from the store's pool during setup can deadlock a small pool.
    async with await AsyncConnection.connect(db_url, autocommit=True) as conn:
        try:
            # Use a literal schema name to keep the statement free of interpolation.
            # Keep it in sync with _PG_SCHEMA.
            await conn.execute("CREATE SCHEMA IF NOT EXISTS agent_memory")
        except Exception as exc:
            raise RuntimeError(
                f"Could not create memory schema {_PG_SCHEMA!r}. The "
                "database role needs either CREATE on the database or an "
                "existing schema it can write to (ask ops for: GRANT "
                f"USAGE, CREATE ON SCHEMA {_PG_SCHEMA} TO <role>)."
            ) from exc
        # Poll for the advisory lock to avoid blocking another worker's migration.
        # CREATE INDEX CONCURRENTLY waits for older transactions to finish.
        # A worker blocked in pg_advisory_lock would hold such a transaction open.
        while True:
            cursor = await conn.execute(
                "SELECT pg_try_advisory_lock(%s)", (_PG_SETUP_LOCK_ID,)
            )
            row = await cursor.fetchone()
            if row is not None and bool(row[0]):
                break
            await asyncio.sleep(0.1)
        try:
            await store.setup()
            # Daily model usage cost per user (see usage_limits.py).
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_memory.daily_usage ("
                "day date NOT NULL, user_id text NOT NULL, "
                "cost_usd double precision NOT NULL, "
                "PRIMARY KEY (day, user_id))"
            )
            # Campus page passages, descriptions of linked pages, and their embeddings (see knowledge/index.py).
            for table in ("campus_passages", "campus_linked_pages"):
                await conn.execute(
                    f"CREATE TABLE IF NOT EXISTS agent_memory.{table} ("
                    "key text PRIMARY KEY, url text NOT NULL, title text NOT NULL, "
                    "heading text NOT NULL, body text NOT NULL, "
                    "read_at timestamptz NOT NULL, topic text NOT NULL, "
                    "embedding real[] NOT NULL)"
                )
            # The time at which the linked pages were last read completely.
            await conn.execute(
                "CREATE TABLE IF NOT EXISTS agent_memory.campus_crawl ("
                "finished_at timestamptz NOT NULL)"
            )
        finally:
            await conn.execute("SELECT pg_advisory_unlock(%s)", (_PG_SETUP_LOCK_ID,))


async def store_is_ready() -> bool:
    """Return whether the store can answer a query."""
    try:
        store = await ensure_store()
        await store.asearch(("healthcheck", FACTS), limit=1)
    except Exception:
        logger.warning("memory readiness check failed", exc_info=True)
        return False
    return True


def has_index(store: BaseStore) -> bool:
    """Return whether the store supports semantic search."""
    return getattr(store, "index_config", None) is not None


def now_iso() -> str:
    """Return the current UTC time in ISO 8601 format."""
    return datetime.now(UTC).isoformat()


def item_text(item: SearchItem) -> str:
    """Return the fact text stored in an item."""
    return str(item.value.get("text", "")).strip()


async def search(
    store: BaseStore,
    namespace: tuple[str, str],
    query: str | None,
    limit: int,
    *,
    offset: int = 0,
    suppress_errors: bool = True,
) -> list[SearchItem]:
    """Search a namespace, or list its items when no query or index is available.

    Log a failed lookup and return an empty list by default, so that a memory
    failure does not fail the request. Pass ``suppress_errors=False`` to raise
    instead.

    Listings without a query are ordered newest first on PostgreSQL and oldest
    first on InMemoryStore. Order-dependent behavior therefore differs between
    production and local runs.
    """
    if not is_valid_user_id(namespace[0]):
        # Revalidate the namespace key at the shared read boundary.
        return []
    try:
        # Use semantic search when both a query and an index are available.
        if query and has_index(store):
            return await store.asearch(
                namespace, query=query, limit=limit, offset=offset
            )
        return await store.asearch(namespace, limit=limit, offset=offset)
    except Exception:
        if not suppress_errors:
            raise
        logger.warning(
            "memory search failed for namespace %s", namespace[1:], exc_info=True
        )
        return []
