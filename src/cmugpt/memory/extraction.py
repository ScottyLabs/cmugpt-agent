"""Extract facts about the user from a completed exchange.

Extraction runs in the background after the response and is rate limited per
user. Only the facts the extraction model returns are stored, through
`add_fact`. Raw chat messages are not stored.
"""

from __future__ import annotations

import json
import time
from collections import deque

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.store.base import BaseStore

from ..llm import chat_model
from ..settings import get_settings
from .facts import add_fact
from .store import FACTS, item_text, search

# Rate limits for learn(). Each run makes one extraction model call.
LEARN_MIN_INTERVAL_SECONDS = 2.0
LEARN_MAX_PER_HOUR = 60


# System prompt for the extraction model.

_EXTRACTION_SYSTEM = (
    "You maintain a long-term memory of durable facts about a user across "
    "chats. Given the latest exchange, output a JSON array of short, "
    "third-person facts about the USER that are stable and useful to remember "
    "in future conversations (identity, role, stable preferences, ongoing "
    "context). Rules:\n"
    "- Only facts the user stated or clearly implied about themselves.\n"
    "- No transient or one-off details (today's plan, a single lookup, the "
    "answer to the current question).\n"
    "- No sensitive data beyond what the user volunteered.\n"
    "- Each fact under 120 characters; do not restate the existing facts.\n"
    "- If nothing qualifies, output []. Output ONLY the JSON array."
)


# Timestamps of each user's recent learn() runs, kept per process.
_learn_history: dict[str, deque[float]] = {}


def _learn_allowed(user_id: str, *, now: float | None = None) -> bool:
    """Return whether the user may run extraction now, and record the run.

    Enforce a minimum interval between runs and an hourly limit.
    """
    current = time.monotonic() if now is None else now
    # Remove idle users once more than 10,000 are tracked, to bound memory use.
    if len(_learn_history) > 10_000:
        stale = [
            uid
            for uid, times in _learn_history.items()
            if not times or current - times[-1] > 3600
        ]
        for uid in stale:
            del _learn_history[uid]
    # Discard runs older than one hour.
    times = _learn_history.setdefault(user_id, deque())
    while times and current - times[0] > 3600:
        times.popleft()
    # Enforce the minimum interval and the hourly limit.
    if times and current - times[-1] < LEARN_MIN_INTERVAL_SECONDS:
        return False
    if len(times) >= LEARN_MAX_PER_HOUR:
        return False
    times.append(current)
    return True


def _extractor_model() -> ChatOpenAI:
    """Return the chat model used for extraction."""
    return chat_model(get_settings().memory_extraction_model, temperature=0.0)


def _parse_facts(raw: str) -> list[str]:
    """Return the facts in the first JSON array of the model's reply.

    Ignore text before or after the array. Return an empty list if the reply
    cannot be parsed.
    """
    start = raw.find("[")
    if start == -1:
        return []
    try:
        data, _ = json.JSONDecoder().raw_decode(raw[start:].strip())
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []
    return [
        entry.strip()[:200]
        for entry in data
        if isinstance(entry, str) and entry.strip()
    ]


async def learn(
    store: BaseStore,
    user_id: str,
    user_text: str,
    assistant_text: str,
) -> None:
    """Extract facts from the latest exchange and store them.

    Skip extraction when the user's message is empty or the rate limit is
    reached.
    """
    if not user_text.strip():
        return
    if not _learn_allowed(user_id):
        return

    # Include existing memories to reduce duplicate fact extraction.
    existing = await search(store, (user_id, FACTS), user_text, 12)
    known = "\n".join(f"- {item_text(item)}" for item in existing if item_text(item))
    payload = (
        f"Latest exchange:\nUser: {user_text}\nAssistant: {assistant_text}\n\n"
        f"Existing known facts:\n{known or '(none)'}"
    )
    response = await _extractor_model().ainvoke(
        [SystemMessage(content=_EXTRACTION_SYSTEM), HumanMessage(content=payload)]
    )
    content = response.content if isinstance(response.content, str) else ""
    # Save the extracted facts. add_fact merges duplicates.
    for fact in _parse_facts(content):
        await add_fact(store, user_id, fact, source="extraction")
