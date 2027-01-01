"""Check a sample of answers against the data they were based on.

A small model compares an answer with the tool results and CMU pages that the
agent used, and lists the facts that neither of them states. The check runs in
the background after the answer, so it adds no delay. Only the kinds of
unsupported facts are logged, because answers can contain personal information.
"""

import json
import logging
import random
from collections import Counter
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from .llm import chat_model
from .settings import get_settings

logger = logging.getLogger(__name__)

# Maximum length of the data sent to the checking model.
_MAX_EVIDENCE_CHARS = 40_000

_KINDS = ("hours", "date", "price", "place", "contact", "person", "item", "other")

_SYSTEM_PROMPT = (
    "You check whether an answer about Carnegie Mellon University is supported "
    "by the data it was based on. You receive the question, the data, and the "
    "answer. Find each campus fact in the answer that the data does not state or "
    "that contradicts the data: opening hours, dates, prices, places, contact "
    "details, people, or items of a list.\n"
    "Do not report:\n"
    "- facts that the data states in other words, or that follow from it, such "
    "as 'closed now' when the data gives the hours and the current time\n"
    "- advice, courtesy, offers of help, or statements about the user\n"
    "- statements that something was not found or is not listed\n"
    "- well-known names, such as what an abbreviation stands for\n"
    "- official websites, phone numbers for emergencies, or remarks that a map "
    "is attached\n"
    'Reply with only JSON: {"unsupported": [{"claim": "...", "kind": "..."}]}. '
    f"`kind` is one of: {', '.join(_KINDS)}. Use an empty list if every fact is "
    "supported."
)


@dataclass(frozen=True)
class UnsupportedClaim:
    """A fact in an answer that the data does not state."""

    claim: str
    kind: str


def _parse(reply: str) -> list[UnsupportedClaim]:
    """Return the claims in the model's reply. Raise ValueError if it is not JSON."""
    start = reply.find("{")
    if start == -1:
        raise ValueError("the reply has no JSON")
    data, _ = json.JSONDecoder().raw_decode(reply[start:])
    return [
        UnsupportedClaim(
            str(entry.get("claim", "")),
            kind if (kind := entry.get("kind")) in _KINDS else "other",
        )
        for entry in data.get("unsupported", [])
        if isinstance(entry, dict)
    ]


async def find_unsupported_claims(
    question: str, answer: str, evidence: str
) -> list[UnsupportedClaim]:
    """Return the facts in the answer that the evidence does not support."""
    model = chat_model(
        get_settings().answer_check_model, temperature=0.0, reasoning_effort="low"
    )
    reply = await model.ainvoke(
        [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"<question>\n{question}\n</question>\n\n"
                    f"<data>\n{evidence[:_MAX_EVIDENCE_CHARS]}\n</data>\n\n"
                    f"<answer>\n{answer}\n</answer>"
                )
            ),
        ]
    )
    return _parse(str(reply.content))


def is_sampled() -> bool:
    """Return whether to check the current answer."""
    return random.random() < get_settings().answer_check_rate


async def check_answer(
    question: str, answer: str, evidence: str, *, model: str, tools: list[str]
) -> None:
    """Check an answer and log the result."""
    claims = await find_unsupported_claims(question, answer, evidence)
    kinds = Counter(claim.kind for claim in claims)
    logger.log(
        logging.WARNING if claims else logging.INFO,
        "answer_check result=%s model=%s tools=%s unsupported=%s",
        "unsupported" if claims else "supported",
        model,
        ",".join(tools),
        ",".join(f"{kind}:{count}" for kind, count in sorted(kinds.items())) or "-",
    )
