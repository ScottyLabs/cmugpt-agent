"""Unit tests for per-user memory (cmugpt.memory).

The tests need no database or network. They use an ``InMemoryStore`` and a
deterministic bag-of-words embedding in place of OpenAI, so semantic search,
deduplication, and forget give repeatable results. `learn` is tested with a
stubbed extraction model.
"""

import re
import zlib
from collections.abc import Sequence
from math import sqrt
from typing import Any, cast
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langgraph.store.base import IndexConfig, SearchItem
from langgraph.store.memory import InMemoryStore

from cmugpt import memory
from cmugpt.memory.store import _conn_string

_EMBED_DIMS = 64


def _fake_embed(texts: Sequence[str]) -> list[list[float]]:
    """Return L2-normalized bag-of-words vectors.

    Texts that share words have high cosine similarity, which is enough to
    exercise semantic search, deduplication, and forget without a model.
    """
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * _EMBED_DIMS
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[zlib.crc32(word.encode()) % _EMBED_DIMS] += 1.0
        norm = sqrt(sum(value * value for value in vec)) or 1.0
        vectors.append([value / norm for value in vec])
    return vectors


def _indexed_store() -> InMemoryStore:
    """Return an in-memory store indexed with the fake embedding."""
    index = cast(
        IndexConfig,
        {"dims": _EMBED_DIMS, "embed": _fake_embed, "fields": ["text"]},
    )
    return InMemoryStore(index=index)


def assert_true(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)


def assert_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


async def test_recall_roundtrip_and_isolation() -> None:
    store = _indexed_store()
    await memory.add_fact(store, "u1", "Is a CS sophomore at CMU")
    await memory.add_fact(store, "u1", "Vegetarian, avoid meat dining recs")

    block = await memory.recall(store, "u1", "dining recommendations for tonight")
    assert_true("Vegetarian" in block, "recall surfaces a stored fact")
    assert_true("Memory about this user" in block, "recall has a header")
    assert_true(
        'USER_MEMORY trust="untrusted-data"' in block,
        "facts are wrapped as untrusted data (injection defense)",
    )

    # Another user's recall returns nothing.
    other = await memory.recall(store, "u2", "anything at all")
    assert_equal(other, "", "recall is isolated per user")


async def test_dedup_skips_duplicates() -> None:
    store = _indexed_store()
    first, first_status = await memory.add_fact(store, "u1", "Lives in Morewood")
    dup, dup_status = await memory.add_fact(store, "u1", "lives in morewood")
    assert_true(first is not None, "first fact stored")
    assert_equal(first_status, "saved", "first fact reports saved")
    assert_equal(dup, first, "duplicate collapses onto the existing fact")
    assert_true(dup_status in ("duplicate", "updated"), "duplicate is not a failure")
    facts = await memory.list_facts(store, "u1")
    assert_equal(len(facts), 1, "only one fact persisted")

    # Saving the same fact again reports success rather than an error.
    tools = memory.build_memory_tools(store, "u1")
    remember = next(t for t in tools if t.name == memory.REMEMBER_TOOL)
    receipt = await remember.ainvoke({"fact": "Lives in Morewood"})
    assert_true(
        "Already in memory" in receipt["message"]
        or "Updated memory" in receipt["message"],
        "re-remember confirms instead of failing",
    )


async def test_explicit_save_promotes_learned_duplicate() -> None:
    store = _indexed_store()
    learned_id, _ = await memory.add_fact(
        store,
        "u1",
        "Prefers quiet study spaces",
        source="extraction",
    )
    remembered_id, promote_status = await memory.add_fact(
        store,
        "u1",
        "prefers QUIET study spaces",  # The user's restated wording.
        source="tool",
    )
    assert_equal(
        remembered_id,
        learned_id,
        "an explicit save promotes rather than duplicates an auto-learned fact",
    )
    assert_equal(promote_status, "updated", "promotion is reported as an update")
    items, total = await memory.list_memory_items(store, "u1")
    assert_equal(total, 1, "promotion keeps one fact")
    assert_equal(items[0]["type"], "remembered", "explicit intent is reflected")
    assert_equal(
        items[0]["text"],
        "prefers QUIET study spaces",
        "an explicit restatement's wording replaces the auto-learned text",
    )


async def test_forget_removes_best_match() -> None:
    store = _indexed_store()
    await memory.add_fact(store, "u1", "Allergic to peanuts")
    await memory.add_fact(store, "u1", "Prefers window seats")

    message = await memory.forget(store, "u1", "allergic to peanuts")
    assert_true("Forgot" in message, "forget confirms removal")
    remaining = await memory.list_facts(store, "u1")
    assert_true(
        all("peanut" not in fact["text"].lower() for fact in remaining),
        "the peanut fact is gone",
    )
    assert_equal(len(remaining), 1, "the unrelated fact survives")

    # An unrelated query should not delete anything.
    miss = await memory.forget(store, "u1", "favorite programming language")
    assert_true("No matching" in miss, "weak match is a no-op")


async def test_forget_tool_scales_from_one_to_everything() -> None:
    store = _indexed_store()
    tools = memory.build_memory_tools(store, "u1")
    forget_tool = next(t for t in tools if t.name == memory.FORGET_TOOL)

    await memory.add_fact(store, "u1", "Allergic to peanuts")
    await memory.add_fact(store, "u1", "Prefers window seats")
    await memory.add_fact(store, "u1", "Majors in ECE")

    # A call that names several facts needs confirmation.
    # Without it, the tool removes nothing and reports what it would delete.
    preview = await forget_tool.ainvoke(
        {"facts": ["allergic to peanuts", "prefers window seats"]}
    )
    assert_true("Nothing was forgotten yet" in preview, "multi-delete asks first")
    assert_true(
        "Allergic to peanuts" in preview and "window seats" in preview,
        "the confirmation preview names what is at stake",
    )
    assert_equal(
        len(await memory.list_facts(store, "u1")), 3, "unconfirmed call deletes nothing"
    )

    # With confirmed=true, the named facts are removed.
    # The unmatched entry is reported.
    multi = await forget_tool.ainvoke(
        {
            "facts": ["allergic to peanuts", "prefers window seats", "owns a boat"],
            "confirmed": True,
        }
    )
    assert_true("Allergic to peanuts" in multi, "first removal is reported")
    assert_true("window seats" in multi, "second removal is reported")
    assert_true("no close match" in multi, "the unmatched entry is reported")
    remaining = await memory.list_facts(store, "u1")
    assert_equal(len(remaining), 1, "exactly the named facts were removed")

    # everything=true clears the user's memory and reports the count.
    receipt = await forget_tool.ainvoke({"everything": True})
    assert_true("Forgot all 1" in receipt, "clear-all reports the count")
    assert_equal(await memory.list_facts(store, "u1"), [], "all facts removed")

    # Clearing an empty store and calling with no arguments are both no-ops.
    empty = await forget_tool.ainvoke({"everything": True})
    assert_true("No matching" in empty, "clearing nothing is a no-op")
    noargs = await forget_tool.ainvoke({})
    assert_true("No matching" in noargs, "no arguments is a no-op")

    # A single fact needs no confirmation.
    await memory.add_fact(store, "u1", "Allergic to peanuts")
    single = await forget_tool.ainvoke({"facts": ["allergic to peanuts"]})
    assert_true("Forgot" in single, "single-fact forget still works")


async def test_forget_asks_when_ambiguous() -> None:
    store = _indexed_store()
    tools = memory.build_memory_tools(store, "u1")
    forget_tool = next(t for t in tools if t.name == memory.FORGET_TOOL)

    await memory.add_fact(store, "u1", "Allergic to peanuts")
    await memory.add_fact(store, "u1", "Allergic to shellfish")

    # Use matching similarity scores to exercise ambiguous deletion.
    # Nothing is deleted, and both candidates are reported.
    reply = await forget_tool.ainvoke({"facts": ["allergic"]})
    assert_true(
        "several remembered facts could match" in reply,
        "ambiguous request reports the candidates",
    )
    assert_true("peanuts" in reply and "shellfish" in reply, "both candidates named")
    items = await memory.list_facts(store, "u1")
    assert_equal(len(items), 2, "nothing was deleted on ambiguity")

    # An exact restatement deletes only that fact.
    confirmed = await forget_tool.ainvoke({"facts": ["Allergic to peanuts"]})
    assert_true("Forgot: Allergic to peanuts" in confirmed, "exact quote deletes")
    remaining = await memory.list_facts(store, "u1")
    assert_equal(len(remaining), 1, "only the confirmed fact was removed")
    assert_true("shellfish" in remaining[0]["text"], "the other fact survives")


async def test_forget_preview_lists_exactly_what_is_removed() -> None:
    store = _indexed_store()
    tools = memory.build_memory_tools(store, "u1")
    forget_tool = next(t for t in tools if t.name == memory.FORGET_TOOL)

    await memory.add_fact(store, "u1", "Allergic to peanuts")
    await memory.add_fact(store, "u1", "Allergic to shellfish")
    await memory.add_fact(store, "u1", "Prefers window seats")

    # The shellfish fact resembles the first request, but it is not the best match.
    # The preview must name only the facts that the confirmed call removes.
    requests = ["allergic to peanuts", "prefers window seats"]
    preview = await forget_tool.ainvoke({"facts": requests})
    assert_true("Nothing was forgotten yet" in preview, "multi-delete asks first")
    assert_true(
        "peanuts" in preview and "window seats" in preview,
        "the preview names both targets",
    )
    assert_true("shellfish" not in preview, "the preview omits a fact that stays")

    await forget_tool.ainvoke({"facts": requests, "confirmed": True})
    remaining = [fact["text"] for fact in await memory.list_facts(store, "u1")]
    assert_equal(remaining, ["Allergic to shellfish"], "only previewed facts are gone")


async def test_forget_preview_follows_earlier_removals() -> None:
    store = _indexed_store()
    tools = memory.build_memory_tools(store, "u1")
    forget_tool = next(t for t in tools if t.name == memory.FORGET_TOOL)

    await memory.add_fact(store, "u1", "Allergic to peanuts")
    await memory.add_fact(store, "u1", "Allergic to shellfish")

    # The first request removes the peanut fact.
    # The second request then matches only the shellfish fact, so both are removed.
    requests = ["allergic to peanuts", "allergic peanuts"]
    preview = await forget_tool.ainvoke({"facts": requests})
    assert_true(
        "peanuts" in preview and "shellfish" in preview,
        "the preview names every fact that the confirmed call removes",
    )

    await forget_tool.ainvoke({"facts": requests, "confirmed": True})
    assert_equal(await memory.list_facts(store, "u1"), [], "both facts are gone")


async def test_forget_preview_skips_ambiguous_requests() -> None:
    store = _indexed_store()
    tools = memory.build_memory_tools(store, "u1")
    forget_tool = next(t for t in tools if t.name == memory.FORGET_TOOL)

    await memory.add_fact(store, "u1", "Allergic to peanuts")
    await memory.add_fact(store, "u1", "Allergic to shellfish")

    # Each request matches both facts equally, so forget would remove neither.
    # The tool does not ask to confirm a removal.
    reply = await forget_tool.ainvoke({"facts": ["allergic", "allergic to"]})
    assert_equal(reply, "No matching memory found to forget.", "nothing is removable")
    assert_equal(len(await memory.list_facts(store, "u1")), 2, "nothing was deleted")


async def test_forget_preview_without_index() -> None:
    store = InMemoryStore()  # No embeddings, so forget uses keyword overlap.
    tools = memory.build_memory_tools(store, "u1")
    forget_tool = next(t for t in tools if t.name == memory.FORGET_TOOL)

    await memory.add_fact(store, "u1", "Allergic to peanuts")
    await memory.add_fact(store, "u1", "Allergic to shellfish")
    await memory.add_fact(store, "u1", "Prefers window seats")

    # The first request is ambiguous, so only the second request removes a fact.
    requests = ["allergic", "window seats"]
    preview = await forget_tool.ainvoke({"facts": requests})
    assert_true("window seats" in preview, "the preview names the clear match")
    assert_true(
        "peanuts" not in preview and "shellfish" not in preview,
        "the preview omits the ambiguous matches",
    )

    result = await forget_tool.ainvoke({"facts": requests, "confirmed": True})
    assert_true("Forgot: Prefers window seats" in result, "the clear match is removed")
    assert_equal(len(await memory.list_facts(store, "u1")), 2, "the others remain")


class _FailingSearchStore(InMemoryStore):
    """An indexed in-memory store whose next `failures` semantic searches raise."""

    failures = 0

    async def asearch(
        self,
        namespace_prefix: tuple[str, ...],
        /,
        *,
        query: str | None = None,
        filter: dict[str, Any] | None = None,  # noqa: A002 - matches BaseStore
        limit: int = 10,
        offset: int = 0,
        refresh_ttl: bool | None = None,
    ) -> list[SearchItem]:
        if query and self.failures > 0:
            self.failures -= 1
            raise TimeoutError("embedding request timed out")
        return await super().asearch(
            namespace_prefix,
            query=query,
            filter=filter,
            limit=limit,
            offset=offset,
            refresh_ttl=refresh_ttl,
        )


async def test_forget_preview_search_failure_deletes_nothing() -> None:
    index = cast(
        IndexConfig,
        {"dims": _EMBED_DIMS, "embed": _fake_embed, "fields": ["text"]},
    )
    store = _FailingSearchStore(index=index)
    tools = memory.build_memory_tools(store, "u1")
    forget_tool = next(t for t in tools if t.name == memory.FORGET_TOOL)

    await memory.add_fact(store, "u1", "Allergic to peanuts")
    await memory.add_fact(store, "u1", "Prefers window seats")

    # A failed search returns no matches, so the preview is empty.
    # Searches succeed again afterward, but nothing is removed without confirmation.
    store.failures = 2
    await forget_tool.ainvoke({"facts": ["allergic to peanuts", "window seats"]})
    assert_equal(len(await memory.list_facts(store, "u1")), 2, "nothing was deleted")


async def test_memory_tools_write_to_namespace() -> None:
    store = _indexed_store()
    tools = memory.build_memory_tools(store, "u1")
    assert_equal(
        {tool.name for tool in tools},
        {memory.REMEMBER_TOOL, memory.FORGET_TOOL},
        "both memory tools are built",
    )

    remember = next(tool for tool in tools if tool.name == memory.REMEMBER_TOOL)
    result = await remember.ainvoke({"fact": "Majors in ECE"})
    assert_true(isinstance(result, dict), "remember returns a structured receipt")
    assert_true("Saved to memory" in result["message"], "remember confirms")
    assert_true(bool(result["memory_id"]), "remember receipt includes item id")
    assert_equal(result["fact"], "Majors in ECE", "remember receipt includes fact")

    facts = await memory.list_facts(store, "u1")
    assert_true(any("ECE" in fact["text"] for fact in facts), "fact was written")

    # The tools are bound to u1, so u2 has no facts.
    assert_equal(await memory.list_facts(store, "u2"), [], "tools are user-scoped")


async def test_user_id_wildcard_cannot_cross_read() -> None:
    """A LIKE-wildcard user_id must not read another user's memory."""
    store = _indexed_store()
    await memory.add_fact(store, "alice", "Alice is allergic to shellfish")
    await memory.add_fact(store, "bob", "Bob lives in Morewood")

    # "%" and "_" are SQL LIKE wildcards.
    # LangGraph escapes them, and the allowlist also rejects them.
    assert_true(not memory.is_valid_user_id("%"), "'%' rejected")
    assert_true(not memory.is_valid_user_id("_"), "'_' rejected")
    assert_true(not memory.is_valid_user_id("a.b"), "namespace separator rejected")
    assert_true(not memory.is_valid_user_id(""), "empty rejected")
    assert_true(not memory.is_valid_user_id("x" * 129), "over-long rejected")
    assert_true(memory.is_valid_user_id("alice-123"), "normal id accepted")

    # Every read with a wildcard id returns nothing.
    assert_equal(await memory.recall(store, "%", "anything"), "", "recall blocked")
    assert_equal(await memory.list_facts(store, "%"), [], "list blocked")
    forget_msg = await memory.forget(store, "%", "shellfish")
    assert_true("No matching" in forget_msg, "forget blocked")

    # A write with a wildcard id is skipped.
    blocked_key, blocked_status = await memory.add_fact(store, "%", "injected")
    assert_true(blocked_key is None, "write blocked")
    assert_equal(blocked_status, "skipped", "blocked write reports skipped")
    assert_equal(memory.build_memory_tools(store, "%"), [], "no tools for bad id")


async def test_recall_without_index_degrades() -> None:
    store = InMemoryStore()  # No embeddings, so recall falls back to recency.
    await memory.add_fact(store, "u1", "Plays club soccer on weekends")
    block = await memory.recall(store, "u1", "hobbies")
    assert_true("club soccer" in block, "recall works without an index")


async def test_clear_memory() -> None:
    store = _indexed_store()
    await memory.add_fact(store, "u1", "Uses a standing desk")
    await store.aput(
        ("u1", "episodes"),
        "legacy-turn",
        {"text": "User asked: Where is the nearest gym?", "ts": "2025-01-01"},
    )
    removed = await memory.clear_memory(store, "u1")
    assert_equal(removed, 2, "clear removes facts and legacy raw-chat snippets")
    assert_equal(await memory.list_facts(store, "u1"), [], "nothing remains")


async def test_management_search_and_typed_delete() -> None:
    store = InMemoryStore()
    # Store a learned fact, a remembered fact, and a legacy raw chat entry.
    await memory.add_fact(
        store, "u1", "Prefers quiet study spaces", source="extraction"
    )
    await memory.add_fact(
        store, "u1", "Remember that quiet rooms help me focus", source="tool"
    )
    await store.aput(
        ("u1", "episodes"),
        "legacy-turn",
        {
            "text": "User asked: Help me find a quiet place this afternoon",
            "ts": "2025-01-01",
        },
    )

    matches, total = await memory.list_memory_items(
        store, "u1", query="quiet", limit=20
    )
    assert_equal(total, 2, "literal management search spans both fact origins")
    assert_equal(
        {item["type"] for item in matches},
        {"learned", "remembered"},
        "management results distinguish learned and explicitly saved facts",
    )
    assert_true(
        all("User asked:" not in item["text"] for item in matches),
        "raw chat snippets are never user-visible",
    )

    learned = next(item for item in matches if item["type"] == "learned")
    deleted = await memory.delete_memory_item(
        store, "u1", "learned", str(learned["id"])
    )
    assert_true(deleted, "typed delete removes the requested learned fact")
    learned_items, learned_total = await memory.list_memory_items(
        store, "u1", memory_type="learned"
    )
    assert_equal(learned_items, [], "deleted learned fact is no longer visible")
    assert_equal(learned_total, 0, "learned total updates after deletion")
    legacy = await store.aget(("u1", "episodes"), "legacy-turn")
    assert_true(legacy is not None, "individual fact deletion leaves cleanup scoped")


class _FakeExtractorModel:
    """Stub extraction model that returns one fixed fact."""

    async def ainvoke(self, _messages: Any) -> AIMessage:
        return AIMessage(content='["Asked about the Gates Center location"]')


async def test_learn_never_persists_raw_turns() -> None:
    store = InMemoryStore()
    user = "no-raw-chat-user"
    memory.extraction._learn_history.pop(user, None)
    # Replace the extraction model with a stub that returns a fixed fact.
    # The rest of learn's write path runs without a model call.
    real_extractor = memory.extraction._extractor_model
    memory.extraction._extractor_model = cast(Any, _FakeExtractorModel)
    try:
        await memory.learn(
            store,
            user,
            "Where is Gates Center?",
            "Gates Center is on the east side of campus.",
        )
    finally:
        memory.extraction._extractor_model = real_extractor
    episodes = await store.asearch((user, "episodes"), limit=10)
    assert_equal(episodes, [], "background learning does not store transcript snippets")
    facts = await store.asearch((user, "facts"), limit=10)
    assert_true(
        any("Gates Center" in (item.value.get("text") or "") for item in facts),
        "extracted facts are stored (stubbed extraction reached the write path)",
    )


async def test_clear_memory_beyond_one_page() -> None:
    store = InMemoryStore()
    # Store more entries than a single deletion batch.
    for i in range(1001):
        await store.aput(
            ("u1", "episodes"),
            str(i),
            {"text": f"Past conversation {i}", "ts": f"2026-01-01T00:00:{i:04d}Z"},
        )
    removed = await memory.clear_memory(store, "u1")
    assert_equal(removed, 1001, "clear deletes every page of episodes")
    remaining = await store.asearch(("u1", "episodes"), limit=2000)
    assert_equal(remaining, [], "clear leaves no episode beyond the old 1000 limit")


async def test_forget_keyword_fallback_without_index() -> None:
    store = InMemoryStore()  # No embeddings, so forget uses keyword overlap.
    await memory.add_fact(store, "u1", "Allergic to peanuts")
    await memory.add_fact(store, "u1", "Prefers window seats")

    miss = await memory.forget(store, "u1", "favorite color")
    assert_true("No matching" in miss, "no shared words -> no-op, not arbitrary")
    assert_equal(len(await memory.list_facts(store, "u1")), 2, "nothing deleted")

    hit = await memory.forget(store, "u1", "the peanuts thing")
    assert_true("peanuts" in hit, "keyword overlap picks the right fact")
    remaining = [f["text"] for f in await memory.list_facts(store, "u1")]
    assert_equal(remaining, ["Prefers window seats"], "only the match removed")


async def test_growth_caps_prune_oldest() -> None:
    # Lower the limits so that a few writes exceed the storage limit.
    original_facts = memory.facts.MAX_FACTS
    original_every = memory.facts.CAP_CHECK_EVERY
    memory.facts.MAX_FACTS = 3
    memory.facts.CAP_CHECK_EVERY = 1  # Check the storage limit on every write.
    try:
        store = _indexed_store()
        for i in range(5):
            await memory.add_fact(store, "u1", f"Distinct standalone fact number {i}")
        facts = [f["text"] for f in await memory.list_facts(store, "u1")]
        assert_equal(len(facts), 3, "facts capped")
        assert_true(
            all(f"number {i}" in " ".join(facts) for i in (2, 3, 4)),
            "newest facts survive, oldest evicted",
        )
    finally:
        memory.facts.MAX_FACTS = original_facts
        memory.facts.CAP_CHECK_EVERY = original_every


async def test_explicit_facts_evicted_last() -> None:
    """Extracted facts are evicted before explicit saves, even older ones."""
    original = memory.facts.MAX_FACTS
    original_every = memory.facts.CAP_CHECK_EVERY
    memory.facts.MAX_FACTS = 3
    memory.facts.CAP_CHECK_EVERY = 1
    try:
        store = _indexed_store()
        # Save two explicit facts, then three extracted facts.
        await memory.add_fact(store, "u1", "Shellfish allergy warning", source="tool")
        await memory.add_fact(store, "u1", "Morning class preference", source="tool")
        await memory.add_fact(
            store, "u1", "Note about dining halls", source="extraction"
        )
        await memory.add_fact(
            store, "u1", "Note about campus shuttles", source="extraction"
        )
        await memory.add_fact(
            store, "u1", "Note about library hours", source="extraction"
        )

        remaining = {f["text"] for f in await memory.list_facts(store, "u1")}
        assert_equal(len(remaining), 3, "cap enforced")
        assert_true(
            "Shellfish allergy warning" in remaining
            and "Morning class preference" in remaining,
            "older explicit saves outlive newer extracted facts",
        )
        assert_true(
            "Note about library hours" in remaining,
            "newest extracted fact survives",
        )
    finally:
        memory.facts.MAX_FACTS = original
        memory.facts.CAP_CHECK_EVERY = original_every


def test_learn_rate_limit() -> None:
    """The learn rate limit enforces the minimum interval and the hourly limit."""
    user = "rate-limit-user"
    memory.extraction._learn_history.pop(user, None)
    try:
        assert_true(
            memory.extraction._learn_allowed(user, now=0.0), "first run allowed"
        )
        assert_true(
            not memory.extraction._learn_allowed(user, now=1.0),
            "run inside the minimum interval is blocked",
        )
        assert_true(
            memory.extraction._learn_allowed(user, now=30.0),
            "run after the minimum interval is allowed",
        )

        # Request runs at the minimum interval until the hourly limit applies.
        allowed = 2  # The two runs above that were allowed.
        now = 30.0
        for _ in range(200):
            now += memory.extraction.LEARN_MIN_INTERVAL_SECONDS
            if memory.extraction._learn_allowed(user, now=now):
                allowed += 1
        assert_equal(
            allowed, memory.extraction.LEARN_MAX_PER_HOUR, "hourly ceiling enforced"
        )
    finally:
        memory.extraction._learn_history.pop(user, None)


def test_prompt_memory_section() -> None:
    from cmugpt.prompts import build_system_prompt

    tools = memory.build_memory_tools(InMemoryStore(), "u1")
    with_memory = build_system_prompt(tools)
    assert_true(
        "Persistent user memory" in with_memory,
        "prompt teaches memory when tools present",
    )
    assert_true("`remember`" in with_memory, "prompt names the remember tool")
    assert_true(
        "Never store transient details" in with_memory,
        "prompt bounds what remember may store",
    )

    without_memory = build_system_prompt([])
    assert_true(
        "Persistent user memory" not in without_memory,
        "anonymous turns get no memory section",
    )


def test_parse_edits_is_tolerant() -> None:
    parse = memory.extraction._parse_edits
    edits = parse(
        'Sure: {"add": ["a", 3, " "], "replace": [{"id": 2, "fact": "b"}]} ok'
    )
    assert_equal(edits.add, ["a"], "only non-empty strings are added")
    assert_equal(edits.replace, {2: "b"}, "replacement by number")
    assert_equal(parse('Here you go:\n["x"]\nthanks').add, ["x"], "plain array")
    for raw in ("not json", "{}", "[]", '{"add": null, "replace": [1, {"id": "2"}]}'):
        edits = parse(raw)
        assert_equal((edits.add, edits.replace), ([], {}), f"no edits from {raw!r}")


class _EditingExtractor:
    """Stub extraction model that returns one prepared reply."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def ainvoke(self, messages: Any) -> AIMessage:
        self.prompts.append(str(messages[-1].content))
        return AIMessage(content=self.reply)


async def _learn_with(store: InMemoryStore, user: str, reply: str) -> _EditingExtractor:
    """Run learn with the prepared extraction reply."""
    extractor = _EditingExtractor(reply)
    memory.extraction._learn_history.pop(user, None)
    with patch.object(memory.extraction, "_extractor_model", lambda: extractor):
        await memory.learn(store, user, "I moved to Donner", "Enjoy Donner!")
    return extractor


async def test_learning_replaces_an_outdated_fact() -> None:
    store = _indexed_store()
    await memory.add_fact(store, "mover", "Lives in Mudge", source="tool")
    extractor = await _learn_with(
        store, "mover", '{"add": [], "replace": [{"id": 1, "fact": "Lives in Donner"}]}'
    )
    assert_true(
        "1. Lives in Mudge" in extractor.prompts[0], "stored facts are numbered"
    )
    facts = await memory.list_facts(store, "mover")
    assert_equal([fact["text"] for fact in facts], ["Lives in Donner"], "one fact left")
    assert_equal(facts[0]["source"], "tool", "an explicit fact stays explicit")


async def test_learning_ignores_an_unknown_fact_number() -> None:
    store = _indexed_store()
    await memory.add_fact(store, "mover", "Lives in Mudge")
    await _learn_with(
        store, "mover", '{"replace": [{"id": 7, "fact": "Lives in Donner"}]}'
    )
    facts = await memory.list_facts(store, "mover")
    assert_equal([fact["text"] for fact in facts], ["Lives in Mudge"], "unchanged")


async def test_remember_can_replace_an_outdated_fact() -> None:
    store = _indexed_store()
    await memory.add_fact(store, "mover", "Lives in Mudge")
    remember = memory.build_memory_tools(store, "mover")[0]
    await remember.ainvoke({"fact": "Lives in Donner", "replaces": "lives in mudge"})
    await remember.ainvoke({"fact": "Owns a bike", "replaces": "No such fact"})
    facts = await memory.list_facts(store, "mover")
    assert_equal(
        sorted(fact["text"] for fact in facts),
        ["Lives in Donner", "Owns a bike"],
        "the old fact is replaced, and an unknown one is ignored",
    )


async def test_recall_includes_facts_that_share_no_words_with_the_query() -> None:
    store = _indexed_store()
    await memory.add_fact(store, "veg", "Is vegetarian")
    block = await memory.recall(store, "veg", "any good spots near Gates?")
    assert_true("Is vegetarian" in block, "a short list of facts is recalled in full")


async def test_recall_ranks_facts_when_there_are_many() -> None:
    store = _indexed_store()
    for number in range(memory.facts._RECALL_ALL_FACTS + 5):
        # Write directly, because add_fact merges facts that the fake embedding considers similar.
        await store.aput(("many", "facts"), str(number), {"text": f"Likes {number}"})
    await memory.add_fact(store, "many", "Allergic to peanuts")
    block = await memory.recall(store, "many", "peanuts allergic")
    assert_true("Allergic to peanuts" in block, "the most similar fact is included")
    assert_equal(
        block.count("\n- "), memory.facts._RECALL_TOP_FACTS, "only the top facts"
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "postgresql://db/bark",
            "postgresql://db/bark?client_encoding=utf8"
            "&options=-csearch_path%3Dagent_memory,public",
        ),
        (
            "postgresql:///bark?host=/tmp&options=-cwork_mem%3D8MB",
            "postgresql:///bark?host=/tmp&options=-cwork_mem%3D8MB"
            "&client_encoding=utf8",
        ),
    ],
)
def test_connection_string_keeps_existing_values(url: str, expected: str) -> None:
    assert_equal(_conn_string(url), expected, "connection string")
