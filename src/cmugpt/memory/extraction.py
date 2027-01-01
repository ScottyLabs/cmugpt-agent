"""Learn facts about the user from a completed exchange.

Extraction runs in the background after the response and is rate limited per
user. The extraction model returns new facts and corrections to stored facts.
Raw chat messages are not stored.
"""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.store.base import BaseStore

from ..llm import chat_model, reported_cost
from ..settings import get_settings
from .facts import add_fact, relevant_facts, replace_fact
from .store import item_text

# Rate limits for learn(). Each run makes one extraction model call.
LEARN_MIN_INTERVAL_SECONDS = 2.0
LEARN_MAX_PER_HOUR = 60


# System prompt for the extraction model.

_EXTRACTION_SYSTEM = (
    "You maintain a long-term memory of durable facts about a user across "
    "chats. You receive the latest exchange and the numbered facts already "
    "stored. Output ONLY a JSON object of this form:\n"
    '{"add": ["new fact"], "replace": [{"id": 2, "fact": "corrected fact"}]}\n'
    "Rules:\n"
    "- A fact is short, in the third person, and about the USER. It is stable "
    "and useful in future conversations (identity, role, stable preferences, "
    "ongoing context).\n"
    "- Only use what the user stated or clearly implied about themselves.\n"
    "- No transient or one-off details (today's plan, a single lookup, the "
    "answer to the current question).\n"
    "- No sensitive data beyond what the user volunteered.\n"
    "- Use `replace` when the user's message makes a stored fact outdated or "
    "wrong. Give the number of that fact and the corrected fact. For example, "
    "'I moved to Donner' replaces 'Lives in Mudge' with 'Lives in Donner'. Do "
    "not also put the corrected fact in `add`.\n"
    "- Each fact is under 120 characters. Do not restate stored facts.\n"
    '- If nothing qualifies, output {"add": [], "replace": []}.'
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
    return chat_model(
        get_settings().memory_extraction_model,
        temperature=0.0,
        reasoning_effort="none",
    )


@dataclass
class _MemoryEdits:
    """Changes to a user's facts that the extraction model requested."""

    add: list[str] = field(default_factory=list)
    # Corrected text by the number of the stored fact it replaces.
    replace: dict[int, str] = field(default_factory=dict)


def _fact_texts(entries: object) -> list[str]:
    """Return the non-empty strings in a list, limited in length."""
    if not isinstance(entries, list):
        return []
    return [
        entry.strip()[:200]
        for entry in entries
        if isinstance(entry, str) and entry.strip()
    ]


def _parse_edits(raw: str) -> _MemoryEdits:
    """Return the edits in the first JSON value of the model's reply.

    Ignore text around the JSON and entries with the wrong shape. A plain array
    is read as a list of new facts.
    """
    starts = [position for char in "{[" if (position := raw.find(char)) != -1]
    if not starts:
        return _MemoryEdits()
    try:
        data, _ = json.JSONDecoder().raw_decode(raw[min(starts) :])
    except json.JSONDecodeError:
        return _MemoryEdits()
    if isinstance(data, list):
        return _MemoryEdits(add=_fact_texts(data))
    edits = _MemoryEdits(add=_fact_texts(data.get("add")))
    replacements = data.get("replace")
    for entry in replacements if isinstance(replacements, list) else []:
        if not isinstance(entry, dict):
            continue
        number, texts = entry.get("id"), _fact_texts([entry.get("fact")])
        if isinstance(number, int) and texts:
            edits.replace[number] = texts[0]
    return edits


async def learn(
    store: BaseStore,
    user_id: str,
    user_text: str,
    assistant_text: str,
) -> float:
    """Extract facts from the latest exchange and store them.

    Skip extraction when the user's message is empty or the rate limit is
    reached. Return the cost in US dollars.
    """
    if not user_text.strip():
        return 0.0
    if not _learn_allowed(user_id):
        return 0.0

    # Number the stored facts so that the model can name the ones to correct.
    existing = await relevant_facts(store, user_id, user_text)
    known = "\n".join(
        f"{number}. {item_text(item)}" for number, item in enumerate(existing, start=1)
    )
    payload = (
        f"Latest exchange:\nUser: {user_text}\nAssistant: {assistant_text}\n\n"
        f"Stored facts:\n{known or '(none)'}"
    )
    response = await _extractor_model().ainvoke(
        [SystemMessage(content=_EXTRACTION_SYSTEM), HumanMessage(content=payload)]
    )
    content = response.content if isinstance(response.content, str) else ""
    edits = _parse_edits(content)
    # Correct outdated facts first, so that a new fact is not compared with them.
    for number, text in edits.replace.items():
        if 1 <= number <= len(existing):
            await replace_fact(store, user_id, existing[number - 1], text)
    # add_fact skips a fact that is already stored.
    for text in edits.add:
        await add_fact(store, user_id, text, source="extraction")
    return reported_cost(response)
