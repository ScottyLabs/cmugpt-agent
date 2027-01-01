"""The remember and forget tools available to the model.

Each tool is bound to one user_id when it is built, so the model cannot direct
a call at another user's memory. The graph identifies these tools by a metadata
marker rather than by name, because an MCP server could publish a tool with the
same name.
"""

from __future__ import annotations

from typing import TypedDict

from langchain_core.tools import BaseTool, StructuredTool
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from .facts import add_fact, find_fact, forget, replace_fact, resolve_forget_targets
from .manage import clear_memory
from .store import is_valid_user_id

# Names of the memory tools.
REMEMBER_TOOL = "remember"
FORGET_TOOL = "forget"

# Metadata key that marks the internal memory tools.
# The graph trusts only tools that carry it.
INTERNAL_MEMORY_METADATA = "cmugpt_internal_memory"


def is_internal_memory_tool(tool: BaseTool) -> bool:
    """Return whether the tool is an internal memory tool built in this module."""
    return bool((tool.metadata or {}).get(INTERNAL_MEMORY_METADATA))


class MemoryWriteResult(TypedDict):
    """Result the remember tool returns to the graph."""

    message: str
    memory_id: str
    fact: str


class _RememberArgs(BaseModel):
    fact: str = Field(
        ...,
        description=(
            "One concise, durable fact about the user worth remembering in "
            "future chats (a stable preference, identity, or ongoing context) "
            "- not transient details about the current question."
        ),
    )
    replaces: str | None = Field(
        default=None,
        description=(
            "The exact text of a remembered fact that this one corrects or "
            "makes outdated, for example 'Lives in Mudge' when the user has "
            "moved. Omit when nothing stored is contradicted."
        ),
    )


class _ForgetArgs(BaseModel):
    facts: list[str] | None = Field(
        default=None,
        description=(
            "The remembered facts to remove, one entry per fact, each "
            "quoted or closely paraphrased (for example 'lives in Mudge "
            "House', not 'where I live'). Omit when everything is true."
        ),
    )
    everything: bool = Field(
        default=False,
        description=(
            "Set true ONLY when the user asks to forget everything you "
            "know about them, including 'forget all that' after seeing "
            "their remembered facts."
        ),
    )
    confirmed: bool = Field(
        default=False,
        description=(
            "Required when facts has more than one entry. Set true ONLY "
            "when the user themselves named each of these facts, or has "
            "just answered a question from you confirming exactly which "
            "facts to forget. Never set it on your own inference."
        ),
    )


def build_memory_tools(store: BaseStore, user_id: str) -> list[BaseTool]:
    """Build the remember and forget tools for one user's memory namespace.

    ``user_id`` is fixed when the tools are built and is never supplied by the
    model. Return an empty list for an invalid id.
    """
    if not is_valid_user_id(user_id):
        return []

    async def _remember(fact: str, replaces: str | None = None) -> MemoryWriteResult:
        normalized_fact = " ".join(fact.split())
        # Correct an outdated fact in place so that both versions are not kept.
        if replaces:
            outdated = await find_fact(store, user_id, replaces)
            if outdated and await replace_fact(
                store, user_id, outdated, normalized_fact
            ):
                return MemoryWriteResult(
                    message=f"Updated memory: {normalized_fact}",
                    memory_id=outdated.key,
                    fact=normalized_fact,
                )
        memory_id, status = await add_fact(
            store, user_id, normalized_fact, source="tool"
        )
        if memory_id is None:
            raise ValueError("Memory could not be saved.")
        messages = {
            "saved": f"Saved to memory: {normalized_fact}",
            "updated": f"Updated memory: {normalized_fact}",
            "duplicate": f"Already in memory: {normalized_fact}",
        }
        return MemoryWriteResult(
            message=messages.get(status, f"Saved to memory: {normalized_fact}"),
            memory_id=memory_id,
            fact=normalized_fact,
        )

    async def _forget(
        facts: list[str] | None = None,
        everything: bool = False,
        confirmed: bool = False,
    ) -> str:
        # Clear all of the user's memory.
        if everything:
            removed = await clear_memory(store, user_id)
            if removed == 0:
                return "No matching memory found to forget."
            return f"Forgot all {removed} remembered facts about this user."
        queries = [q for q in (facts or []) if isinstance(q, str) and q.strip()]
        if not queries:
            return "No matching memory found to forget."
        # Require confirmation before removing several facts.
        # A model may expand "forget my allergy" to every matching fact.
        # The tool first reports what would be removed.
        if len(queries) > 1 and not confirmed:
            resolved = await resolve_forget_targets(store, user_id, queries)
            # A failed search also produces an empty preview.
            # Return without deleting, because a later search could succeed.
            if not resolved:
                return "No matching memory found to forget."
            listing = "; ".join(f"'{text}'" for text in resolved)
            return (
                f"Nothing was forgotten yet. This would remove: {listing}. "
                "Confirm with the user exactly which of these to forget, "
                "then call forget again with confirmed=true."
            )
        # Forget each requested fact and group the results.
        forgotten: list[str] = []
        ambiguous: list[str] = []
        unmatched = 0
        for q in queries:
            message = await forget(store, user_id, q)
            if message.startswith("Forgot: "):
                text = message.removeprefix("Forgot: ")
                if text not in forgotten:
                    forgotten.append(text)
            elif "several remembered facts could match" in message:
                ambiguous.append(message)
            else:
                unmatched += 1
        if not forgotten:
            # Prefer the ambiguity message over a plain no-match.
            # The model can then ask the user which fact they meant.
            return ambiguous[0] if ambiguous else "No matching memory found to forget."
        summary = "Forgot: " + "; ".join(forgotten)
        if ambiguous:
            summary += " Also: " + ambiguous[0]
        if unmatched:
            summary += (
                f" ({unmatched} other requested "
                f"fact{'s' if unmatched > 1 else ''} had no close match)"
            )
        return summary

    return [
        StructuredTool.from_function(
            coroutine=_remember,
            name=REMEMBER_TOOL,
            metadata={INTERNAL_MEMORY_METADATA: True},
            description=(
                "Save a durable fact about the user (a stable preference, "
                "identity, or ongoing context) so future chats can use it. Call "
                "this only when the user asks you to remember or keep in mind "
                "the fact. Facts they mention in passing are saved automatically."
            ),
            args_schema=_RememberArgs,
        ),
        StructuredTool.from_function(
            coroutine=_forget,
            name=FORGET_TOOL,
            metadata={INTERNAL_MEMORY_METADATA: True},
            description=(
                "Remove remembered facts about the user. Pass `facts` with "
                "one entry per fact to remove, quoting or closely "
                "paraphrasing each. When the user asks to forget everything "
                "you know about them, set `everything` to true instead."
            ),
            args_schema=_ForgetArgs,
        ),
    ]
