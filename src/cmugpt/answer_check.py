"""Sample campus-data answers and verify their claims against retrieved evidence.

A small model compares a sampled answer with the tool results and CMU pages that
the agent received, and lists the claims they do not support. Verification runs
in the background and does not affect the answer. The log records the number of
unsupported claims of each type, the model, and the tools. It omits the text of
the question, answer, and claims, which can contain personal information.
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

# Maximum number of characters of evidence sent to the model.
_MAX_EVIDENCE_CHARS = 40_000

_KINDS = ("hours", "date", "price", "place", "contact", "person", "item", "other")

_SYSTEM_PROMPT = (
    "Verify the supplied answer about Carnegie Mellon University against the "
    "provided campus evidence. You receive the question, the evidence in "
    "`<data>`, and the answer. Find each campus fact in the answer that the "
    "evidence does not state or that contradicts the evidence: opening hours, "
    "dates, prices, places, contact details, people, or items of a list.\n"
    "Do not report:\n"
    "- facts that the evidence states in other words, or that follow from it, "
    "such as 'closed now' when the evidence gives the hours and the current "
    "time\n"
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
    """An answer claim that is unsupported by the retrieved evidence."""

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
    """Return the claims in the answer that the evidence does not support."""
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
    """Determine whether to sample the answer for verification."""
    return random.random() < get_settings().answer_check_rate


async def check_answer(
    question: str, answer: str, evidence: str, *, model: str, tools: list[str]
) -> None:
    """Verify an answer and log the number of unsupported claims of each type."""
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
