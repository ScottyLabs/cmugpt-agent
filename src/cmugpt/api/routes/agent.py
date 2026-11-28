"""Chat endpoints: the complete reply, the streamed reply, and chat titles."""

import json
import logging
from collections.abc import AsyncIterator, Mapping
from http import HTTPStatus
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from cmugpt.graph import run_agent, stream_agent_response
from cmugpt.memory import is_valid_user_id
from cmugpt.moderation import (
    ALLOW,
    blocked_input_response,
    moderate_text,
    redacted_output_response,
)
from cmugpt.schema import UserInput
from cmugpt.settings import get_settings
from cmugpt.title import generate_chat_title
from cmugpt.token_limits import DailyTokenLimitError, ensure_within_daily_limit

from ..deps import reject_oversized_body, require_shared_secret

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agent", dependencies=[Depends(require_shared_secret)])

# Limits on request input.
# Query and history text is sent to the model.
# user_id is used as a storage namespace.
_MAX_QUERY_CHARS = 8_000
_MAX_USER_ID_CHARS = 128
_MAX_HISTORY_MESSAGES = 40
_MAX_HISTORY_ITEMS = 200
_MAX_HISTORY_MESSAGE_CHARS = 8_000


def _normalize_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the request payload and return the fields for `UserInput`.

    Raise ValueError if a field is missing or invalid.
    """
    # Accept both wrapped ({"data": {...}}) and unwrapped payloads.
    candidate: Any = payload.get("data", payload)
    if not isinstance(candidate, Mapping):
        raise ValueError("Payload must be a JSON object.")

    query = candidate.get("query") or candidate.get("message") or candidate.get("input")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("A non-empty 'query' field is required.")
    if len(query.strip()) > _MAX_QUERY_CHARS:
        raise ValueError(f"'query' must be at most {_MAX_QUERY_CHARS} characters.")

    context = candidate.get("context")
    if context is not None and not isinstance(context, Mapping):
        raise ValueError("'context' must be a JSON object if provided.")

    user_id = candidate.get("user_id")
    if user_id is not None and not isinstance(user_id, str):
        raise ValueError("'user_id' must be a string if provided.")
    # user_id is the memory namespace key.
    # The store matches it as a SQL LIKE pattern.
    # is_valid_user_id accepts only characters that are safe in that pattern.
    if user_id is not None and not is_valid_user_id(user_id):
        raise ValueError(
            "'user_id' must match [A-Za-z0-9@:+=~-] and be at most "
            f"{_MAX_USER_ID_CHARS} characters."
        )

    normalized: dict[str, Any] = {"query": query.strip()}
    if context is not None:
        normalized["context"] = dict(context)
    if user_id is not None:
        normalized["user_id"] = user_id
    return normalized


def _parse_disabled_tools_value(raw: Any) -> list[str]:
    """Return the tool groups the user disabled, as sent by the Surface.

    Unknown group ids are accepted here and ignored later, so the Surface can
    add a toggle before the agent supports it.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="'disabled_tools' must be a list of strings if provided.",
        )
    items = [item for item in raw if isinstance(item, str)]
    if len(items) != len(raw):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="'disabled_tools' must be a list of strings if provided.",
        )
    return items


def _parse_request(
    payload: Any,
) -> tuple[UserInput, str | None, list[dict[str, str]] | None, list[str]]:
    """Validate the body and return (user_input, model, history, disabled_tools)."""
    if not isinstance(payload, Mapping):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be a JSON object.",
        )

    # Read optional fields from wrapped and unwrapped request payloads.
    wrapper: Any = payload.get("data", payload)
    if not isinstance(wrapper, Mapping):
        wrapper = payload

    def _optional(field: str) -> Any:
        value = wrapper.get(field)
        return value if value is not None else payload.get(field)

    try:
        normalized_input = _normalize_payload(payload)
        user_input = UserInput(**normalized_input)
    except (ValueError, ValidationError) as exc:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail=str(exc),
        ) from exc

    # Check the requested model against the allowlist.
    raw_model = _optional("model")
    model = raw_model if isinstance(raw_model, str) else None
    if model is not None and model not in get_settings().allowed_model_list:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="'model' is not an allowed model.",
        )

    # Validate the message history.
    message_history = _optional("message_history")
    if message_history is not None and not isinstance(message_history, list):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="'message_history' must be a list if provided.",
        )
    if isinstance(message_history, list) and len(message_history) > _MAX_HISTORY_ITEMS:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail=f"'message_history' must have at most {_MAX_HISTORY_ITEMS} items.",
        )
    if isinstance(message_history, list):
        # Accept `system` messages because the Surface stores them in its history.
        # They are dropped by sanitize_history before the model call.
        valid_history = all(
            isinstance(item, Mapping)
            and item.get("role") in ("user", "assistant", "system")
            and isinstance(item.get("content"), str)
            for item in message_history
        )
        if not valid_history:
            raise HTTPException(
                status_code=HTTPStatus.BAD_REQUEST,
                detail=(
                    "'message_history' items must be objects with "
                    "'role' in {'user','assistant','system'} and a string "
                    "'content' field."
                ),
            )
        # Trim older history entries and cap the length of each message.
        # Oversized history is truncated rather than rejected.
        message_history = [
            {
                "role": str(item["role"]),
                "content": str(item["content"])[:_MAX_HISTORY_MESSAGE_CHARS],
            }
            for item in message_history[-_MAX_HISTORY_MESSAGES:]
        ]

    return (
        user_input,
        model,
        message_history,
        _parse_disabled_tools_value(_optional("disabled_tools")),
    )


def _enforce_daily_token_limit(user_input: UserInput) -> None:
    """Raise HTTP 429 if the user has exhausted the daily token budget.

    Call this before starting a streaming response. The HTTP status cannot
    change once the response headers have been sent.
    """
    try:
        ensure_within_daily_limit(user_input.user_id)
    except DailyTokenLimitError as exc:
        raise HTTPException(
            status_code=HTTPStatus.TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc


@router.post("/respond")
async def agent_respond(request: Request) -> JSONResponse:
    """Return the complete answer as a JSON object."""
    reject_oversized_body(request)
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be valid JSON object.",
        ) from exc

    # Validate the request and check the token budget.
    user_input, model, message_history, disabled_tools = _parse_request(payload)
    _enforce_daily_token_limit(user_input)

    # Screen the user's message before running the agent.
    verdict = await moderate_text(user_input.query)
    if verdict.action != ALLOW:
        logger.warning(
            "moderation: blocked input (%s: %s)",
            verdict.action,
            ", ".join(verdict.categories),
        )
        return JSONResponse(
            content=blocked_input_response(verdict.action).model_dump(),
            status_code=HTTPStatus.OK,
        )

    try:
        agent_response = await run_agent(
            user_input=user_input,
            model=model or "openai/gpt-5.6-luna",
            message_history=message_history,
            disabled_tools=disabled_tools,
        )
    except Exception as exc:
        # Return a generic error to avoid exposing internal configuration.
        logger.exception("agent execution failed")
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            detail="Agent execution failed.",
        ) from exc

    # Screen the finished answer before returning it.
    out_verdict = await moderate_text(agent_response.response_text)
    if out_verdict.action != ALLOW:
        logger.warning(
            "moderation: redacted reply (%s: %s)",
            out_verdict.action,
            ", ".join(out_verdict.categories),
        )
        agent_response = redacted_output_response(out_verdict.action)

    return JSONResponse(
        content=agent_response.model_dump(),
        status_code=HTTPStatus.OK,
    )


@router.post("/title")
async def agent_title(request: Request) -> JSONResponse:
    """Generate a short chat title from the chat's first user message.

    Returns ``{"title": null}`` if generation fails, so the caller can keep its
    placeholder title.
    """
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be valid JSON object.",
        ) from exc

    query = payload.get("query") if isinstance(payload, Mapping) else None
    if not isinstance(query, str) or not query.strip():
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Field 'query' must be a non-empty string.",
        )

    title = await generate_chat_title(query)
    return JSONResponse(content={"title": title}, status_code=HTTPStatus.OK)


def _sse(event: str, data: dict[str, Any]) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/respond/stream")
async def agent_respond_stream(request: Request) -> StreamingResponse:
    """Stream the answer as Server-Sent Events.

    Emits:
        event: status data: {"text": "<short progress label>"}
        event: map    data: <CMU Maps payload JSON>
        event: memory data: {"op": "add"|"remove", "text": "<confirmation>"}
        event: delta  data: {"text": "<chunk of response_text>"}
        event: done   data: <full AgentResponse JSON>
        event: error  data: {"error": "...", "detail": "..."}
    """
    reject_oversized_body(request)
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Request body must be valid JSON object.",
        ) from exc

    # Validate the request and check the token budget before streaming begins.
    user_input, model, message_history, disabled_tools = _parse_request(payload)
    _enforce_daily_token_limit(user_input)

    async def event_stream() -> AsyncIterator[bytes]:
        try:
            # Screen the user's message before running the agent.
            verdict = await moderate_text(user_input.query)
            if verdict.action != ALLOW:
                logger.warning(
                    "moderation: blocked input (%s: %s)",
                    verdict.action,
                    ", ".join(verdict.categories),
                )
                blocked = blocked_input_response(verdict.action)
                yield _sse("delta", {"text": blocked.response_text}).encode("utf-8")
                yield _sse("done", blocked.model_dump()).encode("utf-8")
                return

            # Forward agent events as they arrive, holding back the `done` event.
            # The Surface stores the `done` payload, so it is moderated first.
            final_payload: dict[str, Any] | None = None
            async for event_name, data in stream_agent_response(
                user_input=user_input,
                model=model or "openai/gpt-5.6-luna",
                message_history=message_history,
                disabled_tools=disabled_tools,
            ):
                if event_name == "done":
                    final_payload = data
                    continue
                yield _sse(event_name, data).encode("utf-8")

            # Moderate the complete answer before emitting the `done` event.
            if final_payload is not None:
                out_verdict = await moderate_text(
                    str(final_payload.get("response_text", ""))
                )
                if out_verdict.action != ALLOW:
                    logger.warning(
                        "moderation: redacted reply (%s: %s)",
                        out_verdict.action,
                        ", ".join(out_verdict.categories),
                    )
                    final_payload = redacted_output_response(
                        out_verdict.action
                    ).model_dump()
                yield _sse("done", final_payload).encode("utf-8")
        except Exception:
            # Log the error and send the client a generic message.
            logger.exception("agent stream failed")
            err = "Agent execution failed."
            yield _sse("error", {"error": err, "detail": err}).encode("utf-8")

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Disable proxy buffering for SSE responses.
            "X-Accel-Buffering": "no",
        },
    )
