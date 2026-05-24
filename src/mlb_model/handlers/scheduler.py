"""Lambda entrypoint for the hourly EventBridge schedule.

EventBridge fires this every hour from 12:00-02:00 UTC (8am-10pm
Eastern, accounting for DST in EventBridge by using both ranges in
the SAM template's cron expressions).

The handler:
  1. Determines today's date in US Eastern.
  2. Pulls the schedule + stats + bullpen ERA from MLB Stats API.
  3. Runs the predictor.
  4. Writes the JSON payload to S3.
"""

from __future__ import annotations

import logging
from typing import Any

from ..pipeline import run_predictions
from ..storage import write_predictions

logging.basicConfig(level=logging.INFO)
LOG = logging.getLogger(__name__)


def handler(event: dict[str, Any], context: Any) -> dict[str, Any]:  # noqa: ARG001
    LOG.info("scheduler invoked: %s", event)
    payload = run_predictions()
    write_predictions(payload)
    return {
        "ok": True,
        "date": payload["date"],
        "count": payload["count"],
    }
