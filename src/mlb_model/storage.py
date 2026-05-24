"""S3-backed cache for the day's predictions.

The scheduled Lambda writes one JSON object per day; the API Lambda
reads the latest. Using S3 (not DynamoDB) because the payload is small,
read-mostly, and it's the cheapest option that survives Lambda restarts.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

LOG = logging.getLogger(__name__)

LATEST_KEY = "predictions/latest.json"


def _bucket() -> str:
    bucket = os.environ.get("PREDICTIONS_BUCKET")
    if not bucket:
        raise RuntimeError("PREDICTIONS_BUCKET env var is not set")
    return bucket


def _client():
    # boto3 is part of the Lambda runtime; importing lazily keeps unit
    # tests free of the dependency.
    import boto3  # noqa: PLC0415

    return boto3.client("s3")


def _is_missing_key_error(exc: Exception) -> bool:
    code = getattr(exc, "response", {}).get("Error", {}).get("Code")
    return code in {"NoSuchKey", "404"}


def write_predictions(payload: dict[str, Any]) -> None:
    """Write today's predictions to S3, both as latest.json and dated archive."""
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    bucket = _bucket()
    s3 = _client()
    dated_key = f"predictions/{payload['date']}.json"
    s3.put_object(
        Bucket=bucket,
        Key=LATEST_KEY,
        Body=body,
        ContentType="application/json",
        CacheControl="max-age=60",
    )
    s3.put_object(
        Bucket=bucket,
        Key=dated_key,
        Body=body,
        ContentType="application/json",
    )
    LOG.info("wrote predictions to s3://%s/%s", bucket, LATEST_KEY)


def read_latest() -> dict[str, Any] | None:
    bucket = _bucket()
    s3 = _client()
    try:
        obj = s3.get_object(Bucket=bucket, Key=LATEST_KEY)
    except Exception as exc:  # boto3 ClientError, lazy-imported
        if _is_missing_key_error(exc):
            return None
        raise
    return json.loads(obj["Body"].read())


def read_for_date(target_date: str) -> dict[str, Any] | None:
    bucket = _bucket()
    s3 = _client()
    key = f"predictions/{target_date}.json"
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
    except Exception as exc:  # boto3 ClientError, lazy-imported
        if _is_missing_key_error(exc):
            return None
        raise
    return json.loads(obj["Body"].read())
