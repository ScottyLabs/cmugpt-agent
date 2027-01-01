"""Check the production services and report an outage as an issue.

A scheduled workflow runs this check (.forgejo/workflows/outage-check.yml). It
runs independently of the agent, so it can also detect agent outages.

One issue stays open during an outage. Its title lists the affected services,
and the check closes it once they have all recovered.
"""

import asyncio
import logging
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import httpx

from .mcp_client import McpConnection

AGENT = "Bark Agent"
AGENT_HEALTH_URL = "https://api.cmugpt-agent.scottylabs.org/api/health"
MCP_URL = "https://api.mcp-server.scottylabs.org/mcp"

TITLE_PREFIX = "Bark outage: "

_TIMEOUT_SECONDS = 20.0
# Report a service only if every attempt fails.
# Restarts and brief network errors are then ignored.
_ATTEMPTS = 3
_RETRY_DELAY_SECONDS = 60.0
_MAX_REASON_CHARS = 300


@dataclass(frozen=True)
class Lookup:
    """A campus service probe with an expected response substring."""

    service: str
    tool: str
    arguments: dict[str, Any]
    expected: str


# The MCP server's health endpoint reports success even when a campus service is down.
# The check therefore makes a real request to each service.
LOOKUPS = (
    Lookup("Dining", "eats_get_all_dining_locations", {}, "locations found"),
    Lookup("Courses", "courses_fetch_course_by_id", {"course_id": "15-122"}, "15-122"),
    Lookup(
        "Course search",
        "courses_search_courses_by_query",
        {"query": "15-122"},
        "15-122",
    ),
    Lookup("CMU Maps", "maps_search_buildings", {"query": "Gates"}, "Gates"),
    Lookup("Bus", "bus_get_bus_predictions", {}, "predictions"),
    Lookup("CMU Guide", "guide_search_guide", {"query": "housing"}, "chunk_id"),
)


async def _agent_problem() -> str | None:
    """Return the health check failure reason, or None if healthy."""
    async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
        response = await client.get(AGENT_HEALTH_URL)
    if response.is_success:
        return None
    return f"The health check returned HTTP {response.status_code}."


async def _lookup_problem(connection: McpConnection, lookup: Lookup) -> str | None:
    """Return the lookup failure reason, or None on success."""
    result = await connection.call_tool(lookup.tool, lookup.arguments)
    text = "".join(getattr(block, "text", "") for block in result.content)
    if result.isError:
        return text
    if lookup.expected not in text:
        return f"The result does not contain {lookup.expected!r}."
    return None


async def _run_checks(services: Iterable[str]) -> dict[str, str]:
    """Check the named services and return the reason for each that is down."""
    # A new connection for each attempt avoids the delay after a failed one.
    connection = McpConnection(MCP_URL)
    checks = {AGENT: _agent_problem} | {
        lookup.service: lambda lookup=lookup: _lookup_problem(connection, lookup)
        for lookup in LOOKUPS
    }

    async def problem(service: str) -> str | None:
        try:
            async with asyncio.timeout(_TIMEOUT_SECONDS):
                return await checks[service]()
        except TimeoutError:
            return f"There was no response within {_TIMEOUT_SECONDS:.0f} seconds."
        except Exception as exc:  # noqa: BLE001 - any failure means the service is down
            return f"{type(exc).__name__}: {exc}"

    try:
        names = list(services)
        reasons = await asyncio.gather(*(problem(name) for name in names))
    finally:
        await connection.close()
    return {
        name: reason[:_MAX_REASON_CHARS]
        for name, reason in zip(names, reasons, strict=True)
        if reason is not None
    }


async def find_problems() -> dict[str, str]:
    """Return the services that fail every attempt, with the latest reason."""
    problems = await _run_checks([AGENT, *(lookup.service for lookup in LOOKUPS)])
    for _ in range(_ATTEMPTS - 1):
        if not problems:
            break
        await asyncio.sleep(_RETRY_DELAY_SECONDS)
        problems = await _run_checks(problems)
    return problems


def _describe(problems: dict[str, str]) -> str:
    """Return the text of the issue."""
    # Indent the error text so it is not rendered as Markdown.
    reasons = "\n\n".join(
        f"**{service}**\n\n    {' '.join(reason.split())}"
        for service, reason in problems.items()
    )
    return (
        "The scheduled health check detected failures in the following "
        "services:\n\n"
        f"{reasons}\n\n"
        "This issue will close automatically once all affected services recover."
    )


async def update_issue(client: httpx.AsyncClient, problems: dict[str, str]) -> str:
    """Open, update, or close the outage issue, and return what was done.

    The base URL of `client` is the API address of the repository.
    """

    async def send(method: str, path: str, **fields: Any) -> Any:
        response = await client.request(method, path, **fields)
        response.raise_for_status()
        return response.json()

    # The newest issues come first, and an outage issue is open only for a short time.
    found = await send(
        "GET", "issues", params={"state": "open", "type": "issues", "limit": 50}
    )
    issue = next((i for i in found if i["title"].startswith(TITLE_PREFIX)), None)
    title = TITLE_PREFIX + ", ".join(problems)

    if issue is None:
        if not problems:
            return "no outage"
        body = {"title": title, "body": _describe(problems)}
        created = await send("POST", "issues", json=body)
        return f"opened issue #{created['number']}"

    path = f"issues/{issue['number']}"
    if not problems:
        comment = "All affected services have recovered."
        await send("POST", f"{path}/comments", json={"body": comment})
        await send("PATCH", path, json={"state": "closed"})
        return f"closed issue #{issue['number']}"
    if issue["title"] == title:
        return f"issue #{issue['number']} is up to date"
    # Post a comment, since editing an issue does not notify watchers.
    comment = f"Services currently affected: {', '.join(problems)}."
    await send("PATCH", path, json={"title": title, "body": _describe(problems)})
    await send("POST", f"{path}/comments", json={"body": comment})
    return f"updated issue #{issue['number']}"


async def _run() -> int:
    """Run the check and return the exit status."""
    problems = await find_problems()
    for service, reason in problems.items():
        print(f"DOWN  {service}: {reason}")
    if not problems:
        print("All services passed the check.")

    # Forgejo sets these in every workflow step. Without them, the check only prints.
    token = os.environ.get("FORGEJO_TOKEN")
    if not token:
        return 1 if problems else 0
    api = os.environ["FORGEJO_API_URL"]
    repository = os.environ["FORGEJO_REPOSITORY"]
    async with httpx.AsyncClient(
        base_url=f"{api}/repos/{repository}/",
        headers={"Authorization": f"token {token}"},
        timeout=_TIMEOUT_SECONDS,
    ) as client:
        print(await update_issue(client, problems))
    # The issue reports the outage. A failed run means that the check itself is broken.
    return 0


def main() -> None:
    """Run the outage check from the command line."""
    # The MCP client logs every failed connection with a traceback.
    logging.disable(logging.CRITICAL)
    sys.exit(asyncio.run(_run()))
