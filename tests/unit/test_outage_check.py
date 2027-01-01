"""Tests for the scheduled outage check against a small copy of the issue API."""

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from cmugpt import outage_check
from cmugpt.outage_check import AGENT, find_problems, update_issue


class Issues:
    """Keep issues and comments the way the Forgejo API does."""

    def __init__(self, *titles: str) -> None:
        self.issues: list[dict[str, Any]] = [
            {"number": n, "title": title, "state": "open", "body": ""}
            for n, title in enumerate(titles, start=1)
        ]
        self.comments: list[tuple[int, str]] = []

    def respond(self, request: httpx.Request) -> httpx.Response:
        fields: dict[str, Any] = json.loads(request.content or "{}")
        parts = request.url.path.removeprefix("/repo/").split("/")
        if request.method == "GET":
            return httpx.Response(
                200, json=[i for i in self.issues if i["state"] == "open"]
            )
        if len(parts) == 1:
            issue = {"number": len(self.issues) + 1, "state": "open", **fields}
            self.issues.append(issue)
            return httpx.Response(201, json=issue)
        issue = self.issues[int(parts[1]) - 1]
        if request.method == "PATCH":
            issue.update(fields)
        else:
            self.comments.append((issue["number"], fields["body"]))
        return httpx.Response(200, json=issue)

    async def update(self, problems: dict[str, str]) -> str:
        async with httpx.AsyncClient(
            base_url="https://forge.test/repo/",
            transport=httpx.MockTransport(self.respond),
        ) as client:
            return await update_issue(client, problems)


async def test_one_issue_follows_an_outage_from_start_to_end() -> None:
    tracker = Issues("Mobile app")

    assert await tracker.update({}) == "no outage"
    assert await tracker.update({"Courses": "no DNS record"}) == "opened issue #2"
    assert tracker.issues[1]["title"] == "Bark outage: Courses"
    assert "no DNS record" in tracker.issues[1]["body"]

    # The same outage must not notify anyone again.
    assert await tracker.update({"Courses": "timeout"}) == "issue #2 is up to date"
    assert tracker.comments == []

    both = {"Courses": "timeout", "Bus": "HTTP 500"}
    assert await tracker.update(both) == "updated issue #2"
    assert tracker.issues[1]["title"] == "Bark outage: Courses, Bus"
    assert tracker.comments == [(2, "Services that are down now: Courses, Bus.")]

    assert await tracker.update({}) == "closed issue #2"
    assert tracker.issues[1]["state"] == "closed"
    assert tracker.issues[0] == {
        "number": 1,
        "title": "Mobile app",
        "state": "open",
        "body": "",
    }

    # A later outage gets its own issue.
    assert await tracker.update({"Bus": "HTTP 500"}) == "opened issue #3"


async def test_failed_requests_to_the_tracker_are_not_hidden() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(403))
    async with httpx.AsyncClient(
        base_url="https://forge.test/repo/", transport=transport
    ) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await update_issue(client, {"Bus": "HTTP 500"})


@pytest.fixture
def services(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """Replace the services. Each tool gives its listed results in order, then works."""
    results: dict[str, list[Any]] = {}
    expected = {lookup.tool: lookup.expected for lookup in outage_check.LOOKUPS}

    class Connection:
        def __init__(self, url: str) -> None: ...

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            planned = results.get(name)
            result = planned.pop(0) if planned else expected[name]
            if isinstance(result, Exception):
                raise result
            text, failed = result if isinstance(result, tuple) else (result, False)
            return SimpleNamespace(content=[SimpleNamespace(text=text)], isError=failed)

        async def close(self) -> None: ...

    async def agent_problem() -> str | None:
        planned = results.get(AGENT)
        return planned.pop(0) if planned else None

    monkeypatch.setattr(outage_check, "McpConnection", Connection)
    monkeypatch.setattr(outage_check, "_agent_problem", agent_problem)
    monkeypatch.setattr(outage_check, "_RETRY_DELAY_SECONDS", 0)
    return results


async def test_services_that_respond_are_not_reported(services: dict[str, Any]) -> None:
    assert await find_problems() == {}


async def test_short_failure_is_not_reported(services: dict[str, Any]) -> None:
    services[AGENT] = ["The health check returned HTTP 503."]
    services["bus_get_bus_predictions"] = [RuntimeError("reset"), RuntimeError("reset")]
    assert await find_problems() == {}


async def test_every_kind_of_failure_is_reported(services: dict[str, Any]) -> None:
    services[AGENT] = ["The health check returned HTTP 503."] * 3
    services["courses_fetch_course_by_id"] = [("Cannot connect to host", True)] * 3
    services["courses_search_courses_by_query"] = ["[]"] * 3
    services["maps_search_buildings"] = [RuntimeError("no session")] * 3

    assert await find_problems() == {
        AGENT: "The health check returned HTTP 503.",
        "Courses": "Cannot connect to host",
        "Course search": "The result does not contain '15-122'.",
        "CMU Maps": "RuntimeError: no session",
    }
