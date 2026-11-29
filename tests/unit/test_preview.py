"""Unit tests for the pull request preview link and the commit in the health check."""

from collections.abc import Iterator
from http import HTTPStatus
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cmugpt.api import server as app_module

SURFACE_SWITCH_URL = "https://cmugpt-surface-api-staging.scottylabs.net/api/dev/agent"


def assert_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")


@pytest.fixture(autouse=True)
def _local_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    # Clear the deployment settings so the tests do not depend on a local .env.
    for name in ("AGENT_SHARED_SECRET", "AGENT_ENV", "APP_URL", "COMMIT_HASH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AGENT_ALLOW_UNAUTHENTICATED", "1")


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app_module.app, follow_redirects=False) as test_client:
        yield test_client


def test_preview_root_opens_the_staging_surface(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    for app_url in (
        "https://cmugpt-agent-agent-pr-37.scottylabs.net",
        "https://cmugpt-agent-agent-pr-37.scottylabs.net/",
    ):
        monkeypatch.setenv("APP_URL", app_url)
        response = client.get("/")
        assert_equal(response.status_code, HTTPStatus.FOUND, app_url)
        assert_equal(
            response.headers["location"], f"{SURFACE_SWITCH_URL}?pr=37", "location"
        )


def test_other_deployments_have_no_root_page(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    for app_url in (
        "",
        "https://cmugpt-agent-agent-staging.scottylabs.net",
        "https://cmugpt-agent-agent-main.scottylabs.net",
        "https://api.cmugpt-agent.scottylabs.org",
        "https://cmugpt-agent-agent-pr-37.scottylabs.net.evil.example",
        "https://cmugpt-agent-agent-pr-037.scottylabs.net",
        "http://cmugpt-agent-agent-pr-37.scottylabs.net",
    ):
        monkeypatch.setenv("APP_URL", app_url)
        response = client.get("/")
        assert_equal(response.status_code, HTTPStatus.NOT_FOUND, repr(app_url))
        assert_equal(response.headers.get("location"), None, f"{app_url!r} location")


def test_health_reports_the_deployed_commit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert_equal(client.get("/api/health").json()["commit"], None, "without a commit")
    monkeypatch.setenv("COMMIT_HASH", "abc1234def5678")
    assert_equal(
        client.get("/api/health").json()["commit"], "abc1234def5678", "deployed commit"
    )
