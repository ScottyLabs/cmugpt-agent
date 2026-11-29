"""Root route that links a pull request preview to the staging Surface."""

import re
from http import HTTPStatus

from fastapi import APIRouter, HTTPException
from fastapi.responses import RedirectResponse

from cmugpt.settings import get_settings

router = APIRouter()

# Kennel deploys each pull request preview at cmugpt-agent-agent-pr-<number>.scottylabs.net.
_PREVIEW_URL_RE = re.compile(
    r"^https://cmugpt-agent-agent-pr-([1-9][0-9]*)\.scottylabs\.net/?$"
)

# Staging Surface route that switches a browser to an agent pull request preview.
_SURFACE_SWITCH_URL = "https://cmugpt-surface-api-staging.scottylabs.net/api/dev/agent"


@router.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    """Redirect a pull request preview to the staging Surface with this agent selected.

    Other deployments have no root page and return 404.
    """
    match = _PREVIEW_URL_RE.match(get_settings().app_url)
    if match is None:
        raise HTTPException(status_code=HTTPStatus.NOT_FOUND, detail="Not Found")
    return RedirectResponse(
        f"{_SURFACE_SWITCH_URL}?pr={match.group(1)}", status_code=HTTPStatus.FOUND
    )
