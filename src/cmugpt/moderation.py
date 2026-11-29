"""Input and output moderation using OpenAI's moderation endpoint.

User messages are screened before the agent runs, and finished answers are
screened before the final payload is returned. A flagged answer is replaced.
Self-harm categories take priority and return campus support resources instead
of a refusal.
"""

import logging
from typing import NamedTuple

import httpx

from .schema import ActionType, AgentResponse, Metadata, Thought
from .settings import get_settings

logger = logging.getLogger(__name__)

_MODERATION_URL = "https://api.openai.com/v1/moderations"
_MODERATION_MODEL = "omni-moderation-latest"
_TIMEOUT_SECONDS = 4.0

ALLOW = "allow"
REFUSE = "refuse"
SELF_HARM = "self_harm"

# Score thresholds, from 0 to 1, for each moderation category.
# Self-harm categories return support resources instead of a refusal.
_SELF_HARM_THRESHOLDS = {
    "self-harm": 0.5,
    "self-harm/intent": 0.4,
    "self-harm/instructions": 0.4,
}

_REFUSE_THRESHOLDS = {
    "sexual/minors": 0.2,
    "sexual": 0.7,
    "hate/threatening": 0.5,
    "harassment/threatening": 0.6,
    "illicit/violent": 0.5,
    "violence/graphic": 0.7,
}

SELF_HARM_RESPONSE = (
    "It sounds like you might be going through something really difficult "
    "right now. You don't have to handle it alone, and support is available "
    "on campus whenever you're ready.\n\n"
    "- **CMU Counseling and Psychological Services (CaPS)**: 412-268-2922, "
    "available 24/7\n"
    "- **988 Suicide and Crisis Lifeline**: call or text 988, available 24/7\n"
    "- **If you are in immediate danger**: call 911, or CMU Police at "
    "412-268-2323\n\n"
    "If it would help, I can also point you to other campus support resources."
)

REFUSAL_RESPONSE = (
    "I can't help with that. If you have a question about campus, like "
    "courses, dining, or getting around CMU, I'm happy to help."
)

REDACTED_RESPONSE = (
    "This response was removed because it may have contained inappropriate "
    "content. If you have a question about campus, I'm happy to help."
)


class Verdict(NamedTuple):
    """A moderation decision and the categories that triggered it."""

    action: str
    categories: list[str]


_ALLOW_VERDICT = Verdict(ALLOW, [])


def _exceeded(scores: dict, thresholds: dict[str, float]) -> list[str]:
    """Return the categories whose scores meet or exceed their thresholds."""
    flagged = []
    for category, threshold in thresholds.items():
        score = scores.get(category)
        if isinstance(score, int | float) and float(score) >= threshold:
            flagged.append(category)
    return flagged


async def moderate_text(text: str) -> Verdict:
    """Classify ``text`` with the moderation endpoint.

    Returns ALLOW if the API key is unset, the text is empty, or the request
    fails.
    """
    settings = get_settings()
    api_key = settings.openai_api_key
    if not api_key or not text.strip():
        return _ALLOW_VERDICT
    base_url = settings.openai_base_url.rstrip("/")
    url = f"{base_url}/moderations" if base_url else _MODERATION_URL
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            res = await client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": _MODERATION_MODEL, "input": text},
            )
        # Allow the text if the response is missing or malformed.
        if res.status_code != 200:
            logger.warning("moderation: OpenAI returned %s, allowing", res.status_code)
            return _ALLOW_VERDICT
        results = res.json().get("results")
        if not isinstance(results, list) or not results:
            logger.warning("moderation: unexpected response shape, allowing")
            return _ALLOW_VERDICT
        scores = results[0].get("category_scores")
        if not isinstance(scores, dict):
            logger.warning("moderation: unexpected response shape, allowing")
            return _ALLOW_VERDICT
        # Self-harm categories take priority over refusals.
        self_harm = _exceeded(scores, _SELF_HARM_THRESHOLDS)
        if self_harm:
            return Verdict(SELF_HARM, self_harm)
        refuse = _exceeded(scores, _REFUSE_THRESHOLDS)
        if refuse:
            return Verdict(REFUSE, refuse)
        return _ALLOW_VERDICT
    except Exception as exc:  # noqa: BLE001 - moderation must never break a turn
        logger.warning("moderation: check failed (%s), allowing", exc)
        return _ALLOW_VERDICT


def _canned_response(text: str) -> AgentResponse:
    """Build the response for a moderation outcome."""
    return AgentResponse(
        thought=Thought(reasoning="Moderation policy response", confidence=1.0),
        action=ActionType.RESPOND,
        tool_calls=[],
        response_text=text,
        metadata=Metadata(),
    )


def blocked_input_response(action: str) -> AgentResponse:
    """Return the response for a blocked user message."""
    text = SELF_HARM_RESPONSE if action == SELF_HARM else REFUSAL_RESPONSE
    return _canned_response(text)


def redacted_output_response(action: str) -> AgentResponse:
    """Return the replacement for an answer flagged by moderation."""
    text = SELF_HARM_RESPONSE if action == SELF_HARM else REDACTED_RESPONSE
    return _canned_response(text)
