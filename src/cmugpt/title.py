"""Generate a chat title from the chat's first user message.

The Surface requests a title once per chat, in parallel with the first agent
request.
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from .llm import chat_model, reported_cost
from .moderation import ALLOW, moderate_text
from .settings import get_settings
from .usage_limits import record_cost

logger = logging.getLogger(__name__)

_MAX_INPUT_CHARS = 600
_MAX_TITLE_CHARS = 48

_SYSTEM_PROMPT = (
    "You write titles for chat conversations. Given the user's first "
    "message, reply with only a title: 2 to 5 words, sentence case, a plain "
    "noun phrase naming the topic. No quotes, no trailing punctuation, no "
    "emojis. Match the message's language."
)


def _clean(raw: str) -> str | None:
    """Clean the model's reply into a title, or return None if it is empty."""
    title = raw.strip().split("\n")[0].strip().strip("\"'" + "\u201c\u201d")
    title = title.rstrip(".!?,;:")
    if not title:
        return None
    if len(title) > _MAX_TITLE_CHARS:
        title = title[: _MAX_TITLE_CHARS - 3].rstrip() + "..."
    return title


async def generate_chat_title(
    first_message: str, *, user_id: str | None = None
) -> str | None:
    """Return a short title for the chat, or None on failure.

    Record the cost against ``user_id`` when one is given.
    Calls without a user_id are not recorded, so they cannot exhaust the
    shared anonymous limit.
    """
    text = first_message.strip()
    if not get_settings().openrouter_api_key or not text:
        return None
    # Do not build a title from a flagged message.
    # "New chat" is the Surface's default title.
    verdict = await moderate_text(text)
    if verdict.action != ALLOW:
        return "New chat"
    # Generate the title from the start of the message.
    model = chat_model(
        get_settings().title_model, temperature=0.0, reasoning_effort="none"
    )
    try:
        reply = await model.ainvoke(
            [
                SystemMessage(content=_SYSTEM_PROMPT),
                HumanMessage(content=text[:_MAX_INPUT_CHARS]),
            ]
        )
        if user_id:
            await record_cost(user_id, reported_cost(reply))
        return _clean(str(reply.content))
    except Exception as exc:  # noqa: BLE001 - never break the turn over a title
        logger.warning("title: generation failed (%s)", exc)
        return None
