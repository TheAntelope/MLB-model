"""Lambda entrypoint behind API Gateway.

Routes:
  GET /predictions          -> latest predictions (today ET)
  GET /predictions/{date}   -> archived predictions for YYYY-MM-DD
  GET /health               -> liveness check

Designed for the Discord bot, so responses are flat JSON with
short keys and no auth wrapping. Throw the URL behind API Gateway
with an API key if you want to gate access.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..storage import read_for_date, read_latest

logging.basicConfig(level=logging.INFO)
LOG = logging.getLogger(__name__)

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _response(status: int, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json",
            "Cache-Control": "max-age=60",
        },
        "body": json.dumps(body, separators=(",", ":")),
    }


def _route(event: dict[str, Any]) -> tuple[str, str]:
    """Extract method and path from either REST or HTTP API events."""
    request_context = event.get("requestContext", {})
    method = (
        event.get("httpMethod")
        or request_context.get("http", {}).get("method")
        or "GET"
    )
    path = (
        event.get("rawPath")
        or event.get("path")
        or request_context.get("http", {}).get("path")
        or "/"
    )
    # HTTP API named stages include the stage prefix in rawPath; strip it.
    stage = request_context.get("stage")
    if stage and stage != "$default":
        prefix = f"/{stage}"
        if path == prefix:
            path = "/"
        elif path.startswith(prefix + "/"):
            path = path[len(prefix):]
    return method.upper(), path


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:  # noqa: ARG001
    method, path = _route(event)
    LOG.info("api request %s %s", method, path)

    if method != "GET":
        return _response(405, {"error": "method not allowed"})

    if path in ("/health", "/ping"):
        return _response(200, {"ok": True})

    if path in ("/predictions", "/predictions/"):
        payload = read_latest()
        if payload is None:
            return _response(
                503,
                {"error": "no predictions available yet; the hourly job has not run."},
            )
        return _response(200, payload)

    m = re.match(r"^/predictions/(?P<date>[^/]+)/?$", path)
    if m:
        target = m.group("date")
        if not DATE_RE.match(target):
            return _response(400, {"error": "date must be YYYY-MM-DD"})
        payload = read_for_date(target)
        if payload is None:
            return _response(404, {"error": f"no predictions for {target}"})
        return _response(200, payload)

    return _response(404, {"error": "not found"})
