"""Chat endpoints: the complete reply, the streamed reply, and chat titles."""

import json
import logging
from collections.abc import AsyncIterator, Mapping
from contextlib import aclosing
from http import HTTPStatus
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from cmugpt.memory import is_valid_user_id
from cmugpt.schema import UserInput
from cmugpt.settings import get_settings
from cmugpt.title import generate_chat_title
from cmugpt.turn import run_turn, stream_turn
from cmugpt.usage_limits import DailyLimitError, ensure_within_daily_limit

from ..deps import read_json_object, require_shared_secret

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/agent", dependencies=[Depends(require_shared_secret)])

# Limits on request input.
# The query is sent to the model, and user_id is used as a storage namespace.
# planning.py limits how much of the message history is sent.
_MAX_QUERY_CHARS = 8_000
_MAX_USER_ID_CHARS = 128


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
    # is_valid_user_id rejects the namespace separator and the SQL LIKE wildcards.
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
    payload: Mapping[str, Any],
) -> tuple[UserInput, str | None, list[dict[str, str]] | None, list[str]]:
    """Validate the body and return (user_input, model, history, disabled_tools)."""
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

    return (
        user_input,
        model,
        message_history,
        _parse_disabled_tools_value(_optional("disabled_tools")),
    )


async def _enforce_daily_limit(user_id: str | None) -> None:
    """Raise HTTP 429 if the user has reached the daily usage limit.

    Call this before any model call or streaming response. The HTTP status
    cannot change once the response headers have been sent.
    """
    try:
        await ensure_within_daily_limit(user_id)
    except DailyLimitError as exc:
        raise HTTPException(
            status_code=HTTPStatus.TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc


@router.post("/respond")
async def agent_respond(request: Request) -> JSONResponse:
    """Return the complete answer as a JSON object."""
    user_input, model, message_history, disabled_tools = _parse_request(
        await read_json_object(request)
    )
    await _enforce_daily_limit(user_input.user_id)
    try:
        response = await run_turn(
            user_input=user_input,
            model=model,
            message_history=message_history,
            disabled_tools=disabled_tools,
        )
    except Exception as exc:
        # Return a generic error to avoid exposing internal configuration.
        logger.exception("agent execution failed")
        raise HTTPException(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            detail="The agent couldn't complete the request.",
        ) from exc
    return JSONResponse(content=response.model_dump(), status_code=HTTPStatus.OK)


@router.post("/title")
async def agent_title(request: Request) -> JSONResponse:
    """Generate a short chat title from the chat's first user message.

    Returns ``{"title": null}`` if generation fails, so the caller can use a
    fallback title. With the optional ``user_id``, the call is checked against
    that user's daily usage limit and its cost is recorded. Without it, the call
    is checked against the shared anonymous limit and its cost is not recorded.
    """
    # The fields are validated like those of a chat request.
    user_input, *_ = _parse_request(await read_json_object(request))
    await _enforce_daily_limit(user_input.user_id)
    title = await generate_chat_title(user_input.query, user_id=user_input.user_id)
    return JSONResponse(content={"title": title}, status_code=HTTPStatus.OK)


def _sse(event: str, data: dict[str, Any]) -> bytes:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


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
    # Validate the request and check the usage limit before streaming begins.
    # The HTTP status cannot change once the response headers have been sent.
    user_input, model, message_history, disabled_tools = _parse_request(
        await read_json_object(request)
    )
    await _enforce_daily_limit(user_input.user_id)

    async def event_stream() -> AsyncIterator[bytes]:
        try:
            # Close the turn when the client disconnects, which stops the model.
            async with aclosing(
                stream_turn(
                    user_input=user_input,
                    model=model,
                    message_history=message_history,
                    disabled_tools=disabled_tools,
                )
            ) as events:
                async for name, data in events:
                    yield _sse(name, data)
        except Exception:
            # Log the error and send the client a generic message.
            logger.exception("agent stream failed")
            err = "The agent couldn't complete the request."
            yield _sse("error", {"error": err, "detail": err})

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
