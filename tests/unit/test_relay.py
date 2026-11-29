"""Unit tests for the OpenAI relay and the agent's use of OPENAI_BASE_URL.

The tests replace OpenAI with an httpx mock transport, so they make no network
requests and need no API key.
"""

import base64
import json
import logging
import struct
import tomllib
from collections.abc import Callable, Iterator
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_openai import OpenAIEmbeddings

from cmugpt import moderation, relay
from cmugpt.memory import store

REAL_KEY = "sk-test-real-openai-key-0000"
RELAY_TOKEN = "relay-token-for-tests-0123456789abcdef"
EMBEDDINGS_URL = "https://api.openai.com/v1/embeddings"
RELAY_URL = "https://cmugpt-agent-relay-main.scottylabs.net/v1"


def assert_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


def assert_true(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Start each test with no OpenAI settings and an empty rate window."""
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_RELAY_TOKEN",
        "RELAY_REQUESTS_PER_MINUTE",
    ):
        monkeypatch.delenv(name, raising=False)
    relay._recent.clear()
    yield
    relay._recent.clear()


def _configure_production(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply the production relay settings."""
    monkeypatch.setenv("OPENAI_API_KEY", REAL_KEY)
    monkeypatch.setenv("OPENAI_RELAY_TOKEN", RELAY_TOKEN)


def _mock_openai(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response],
) -> list[httpx.Request]:
    """Route the relay's OpenAI requests to `handler` and record them."""
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    transport = httpx.MockTransport(record)
    monkeypatch.setattr(
        relay, "_upstream_client", lambda: httpx.AsyncClient(transport=transport)
    )
    return seen


def _ok(_: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"object": "list", "data": []})


def _post(path: str, body: Any, token: str | None = RELAY_TOKEN):
    headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
    content = body if isinstance(body, bytes) else json.dumps(body).encode()
    with TestClient(relay.app) as client:
        return client.post(path, content=content, headers=headers)


EMBEDDING_BODY = {"model": "text-embedding-3-large", "input": [[791, 6460, 374]]}


def _body_of_size(model: str, size: int) -> bytes:
    """Return a request body for `model` that is exactly `size` bytes long."""
    head = f'{{"model":"{model}","input":"'.encode()
    tail = b'"}'
    return head + b"x" * (size - len(head) - len(tail)) + tail


def test_health_does_not_depend_on_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TestClient(relay.app) as client:
        unconfigured = client.get("/api/health")
    assert_equal(unconfigured.status_code, HTTPStatus.OK, "health without settings")
    assert_equal(unconfigured.json()["forwarding"], False, "unconfigured instance")

    _configure_production(monkeypatch)
    with TestClient(relay.app) as client:
        configured = client.get("/api/health")
    assert_equal(configured.json()["forwarding"], True, "production instance")


def test_only_the_production_instance_forwards(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _mock_openai(monkeypatch, _ok)

    # A production instance without the relay token.
    monkeypatch.setenv("OPENAI_API_KEY", REAL_KEY)
    assert_equal(
        _post("/v1/embeddings", EMBEDDING_BODY).status_code,
        HTTPStatus.SERVICE_UNAVAILABLE,
        "no relay token",
    )

    # Staging and preview instances have OPENAI_BASE_URL set.
    _configure_production(monkeypatch)
    monkeypatch.setenv("OPENAI_BASE_URL", RELAY_URL)
    assert_equal(
        _post("/v1/embeddings", EMBEDDING_BODY).status_code,
        HTTPStatus.SERVICE_UNAVAILABLE,
        "instance with OPENAI_BASE_URL set",
    )
    assert_equal(seen, [], "nothing reached OpenAI")


def test_requires_the_relay_token(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_production(monkeypatch)
    seen = _mock_openai(monkeypatch, _ok)

    for token in (None, "", "wrong-token", REAL_KEY):
        response = _post("/v1/embeddings", EMBEDDING_BODY, token=token)
        assert_equal(response.status_code, HTTPStatus.UNAUTHORIZED, f"token {token!r}")
    assert_equal(seen, [], "nothing reached OpenAI")


def test_forwards_the_body_with_the_real_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_production(monkeypatch)

    def answer(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"object": "list", "data": ["upstream"]})

    seen = _mock_openai(monkeypatch, answer)
    # Send the token arrays and base64 encoding that OpenAI clients use.
    body = json.dumps({**EMBEDDING_BODY, "encoding_format": "base64"}).encode()
    response = _post("/v1/embeddings", body)

    assert_equal(response.status_code, HTTPStatus.OK, "forwarded status")
    assert_equal(response.json()["data"], ["upstream"], "OpenAI response returned")
    assert_equal(len(seen), 1, "one request to OpenAI")
    assert_equal(str(seen[0].url), EMBEDDINGS_URL, "fixed OpenAI address")
    assert_equal(seen[0].headers["authorization"], f"Bearer {REAL_KEY}", "real key")
    assert_equal(seen[0].content, body, "body unchanged")


def test_forwards_moderation(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_production(monkeypatch)
    seen = _mock_openai(monkeypatch, _ok)
    body = {"model": "omni-moderation-latest", "input": "hello"}
    assert_equal(
        _post("/v1/moderations", body).status_code, HTTPStatus.OK, "moderation"
    )
    assert_equal(str(seen[0].url), "https://api.openai.com/v1/moderations", "URL")


def test_rejects_other_endpoints_models_and_bodies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _configure_production(monkeypatch)
    seen = _mock_openai(monkeypatch, _ok)

    cases = [
        ("/v1/chat/completions", {"model": "gpt-4o"}, HTTPStatus.NOT_FOUND),
        ("/v1/embeddings", {"model": "text-embedding-3-small"}, HTTPStatus.BAD_REQUEST),
        (
            "/v1/moderations",
            {"model": "text-moderation-stable"},
            HTTPStatus.BAD_REQUEST,
        ),
        ("/v1/embeddings", b"not json", HTTPStatus.BAD_REQUEST),
        ("/v1/embeddings", ["text-embedding-3-large"], HTTPStatus.BAD_REQUEST),
        (
            "/v1/embeddings",
            {**EMBEDDING_BODY, "input": "x" * (300 * 1024)},
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        ),
    ]
    for path, body, expected in cases:
        assert_equal(_post(path, body).status_code, expected, f"{path} {expected}")
    assert_equal(seen, [], "nothing reached OpenAI")


def test_hides_openai_error_details(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _configure_production(monkeypatch)

    def reject(_: httpx.Request) -> httpx.Response:
        message = f"Incorrect API key provided: {REAL_KEY[:3]}...{REAL_KEY[-4:]}"
        return httpx.Response(401, json={"error": {"message": message}})

    _mock_openai(monkeypatch, reject)
    with caplog.at_level(logging.DEBUG):
        response = _post("/v1/embeddings", EMBEDDING_BODY)

    assert_equal(response.status_code, HTTPStatus.UNAUTHORIZED, "client error kept")
    assert_true("Incorrect API key" not in response.text, "OpenAI's text is hidden")
    assert_true(REAL_KEY[-4:] not in response.text, "no part of the key returned")
    assert_true(REAL_KEY not in caplog.text, "key not logged")
    assert_true(RELAY_TOKEN not in caplog.text, "token not logged")


def test_server_errors_and_outages_become_502(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_production(monkeypatch)
    _mock_openai(monkeypatch, lambda _: httpx.Response(500, text="upstream trace"))
    assert_equal(
        _post("/v1/embeddings", EMBEDDING_BODY).status_code,
        HTTPStatus.BAD_GATEWAY,
        "OpenAI server error",
    )

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    _mock_openai(monkeypatch, unreachable)
    assert_equal(
        _post("/v1/embeddings", EMBEDDING_BODY).status_code,
        HTTPStatus.BAD_GATEWAY,
        "OpenAI unreachable",
    )


def test_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_production(monkeypatch)
    monkeypatch.setenv("RELAY_REQUESTS_PER_MINUTE", "2")
    seen = _mock_openai(monkeypatch, _ok)

    statuses = [_post("/v1/embeddings", EMBEDDING_BODY).status_code for _ in range(3)]
    assert_equal(
        statuses,
        [HTTPStatus.OK, HTTPStatus.OK, HTTPStatus.TOO_MANY_REQUESTS],
        "third request in the window",
    )
    assert_equal(len(seen), 2, "only forwarded requests reach OpenAI")


def test_body_limits_depend_on_the_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_production(monkeypatch)
    seen = _mock_openai(monkeypatch, _ok)

    # A query at the agent's character limit can reach about 100 KiB as token arrays.
    long_query = _body_of_size("text-embedding-3-large", 100 * 1024)
    too_large = _body_of_size("text-embedding-3-large", 128 * 1024 + 1)
    # Moderation screens whole answers and is free, so it accepts larger bodies.
    long_answer = _body_of_size("omni-moderation-latest", 200 * 1024)

    assert_equal(
        _post("/v1/embeddings", long_query).status_code, HTTPStatus.OK, "query"
    )
    assert_equal(
        _post("/v1/embeddings", too_large).status_code,
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        "embedding over the limit",
    )
    assert_equal(
        _post("/v1/moderations", long_answer).status_code, HTTPStatus.OK, "answer"
    )
    assert_equal(len(seen), 2, "only accepted requests reach OpenAI")


def test_embedding_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_production(monkeypatch)
    seen = _mock_openai(monkeypatch, _ok)
    clock = [1000.0]
    monkeypatch.setattr(relay, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    large = _body_of_size("text-embedding-3-large", 100 * 1024)

    statuses = [_post("/v1/embeddings", large).status_code for _ in range(3)]
    assert_equal(
        statuses,
        [HTTPStatus.OK, HTTPStatus.OK, HTTPStatus.TOO_MANY_REQUESTS],
        "third 100 KiB request exceeds the 256 KiB budget",
    )

    # Moderation does not count toward the budget, and small embeddings still fit.
    moderation = {"model": "omni-moderation-latest", "input": "hello"}
    assert_equal(_post("/v1/moderations", moderation).status_code, HTTPStatus.OK, "mod")
    assert_equal(
        _post("/v1/embeddings", EMBEDDING_BODY).status_code, HTTPStatus.OK, "small"
    )

    # The budget is available again in the next window.
    clock[0] += 60.0
    assert_equal(_post("/v1/embeddings", large).status_code, HTTPStatus.OK, "next")
    assert_equal(len(seen), 5, "only forwarded requests reach OpenAI")


async def test_openai_client_works_through_the_relay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Send OpenAIEmbeddings requests through the relay, with OpenAI mocked.
    _configure_production(monkeypatch)
    dims = 8

    def embed(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        raw = struct.pack(f"<{dims}f", *([0.5] * dims))
        vector: Any = (
            base64.b64encode(raw).decode()
            if payload.get("encoding_format") == "base64"
            else [0.5] * dims
        )
        inputs = payload["input"] if isinstance(payload["input"], list) else [None]
        data = [
            {"object": "embedding", "index": i, "embedding": vector}
            for i in range(len(inputs))
        ]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": data,
                "model": payload["model"],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    _mock_openai(monkeypatch, embed)
    relay_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=relay.app), base_url="http://relay"
    )
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large",
        dimensions=dims,
        api_key=RELAY_TOKEN,
        base_url="http://relay/v1",
        http_async_client=relay_client,
        check_embedding_ctx_length=False,
    )
    vectors = await embeddings.aembed_documents(["Allergic to peanuts", "Window seat"])
    await relay_client.aclose()

    assert_equal(len(vectors), 2, "one vector per document")
    assert_equal(len(vectors[0]), dims, "vector length")


def test_agent_embeddings_follow_the_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", RELAY_TOKEN)
    direct = store._embeddings()
    assert_true(direct is not None, "embeddings enabled with a key")
    assert_equal(direct.openai_api_base if direct else "", None, "OpenAI by default")

    monkeypatch.setenv("OPENAI_BASE_URL", RELAY_URL)
    relayed = store._embeddings()
    assert_equal(relayed.openai_api_base if relayed else "", RELAY_URL, "relay URL")


async def test_moderation_follows_the_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    urls: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        scores = {"sexual": 0.0}
        return httpx.Response(200, json={"results": [{"category_scores": scores}]})

    real_client = httpx.AsyncClient
    transport = httpx.MockTransport(answer)
    monkeypatch.setattr(
        moderation.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=transport, **kwargs),
    )
    monkeypatch.setenv("OPENAI_API_KEY", RELAY_TOKEN)

    await moderation.moderate_text("hello")
    monkeypatch.setenv("OPENAI_BASE_URL", RELAY_URL + "/")
    await moderation.moderate_text("hello")

    assert_equal(
        urls,
        ["https://api.openai.com/v1/moderations", f"{RELAY_URL}/moderations"],
        "moderation addresses",
    )


def test_only_staging_and_preview_use_the_relay() -> None:
    # Production calls OpenAI directly.
    # Only staging and previews set OPENAI_BASE_URL.
    spec = tomllib.loads(Path("secretspec.toml").read_text())
    profiles = spec["profiles"]
    for name in ("default", "prod", "dev"):
        assert_true(
            "OPENAI_BASE_URL" not in profiles.get(name, {}), f"{name} calls OpenAI"
        )
    for name in ("staging", "preview"):
        entry = profiles[name]["OPENAI_BASE_URL"]
        assert_equal(entry["default"], RELAY_URL, f"{name} relay URL")
        assert_equal(
            profiles[name]["AGENT_ENV"]["default"], "production", f"{name} checks"
        )
    assert_true(
        "OPENAI_RELAY_TOKEN" in profiles["prod"], "the relay token is declared for prod"
    )
    for name in ("default", "staging", "preview", "dev"):
        assert_true(
            "OPENAI_RELAY_TOKEN" not in profiles.get(name, {}),
            f"{name} does not receive the relay token",
        )
