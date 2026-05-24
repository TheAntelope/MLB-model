"""Tests for the API Lambda handler routing logic.

Storage is monkey-patched so we don't need S3 / boto3 credentials.
"""

from __future__ import annotations

import json

import pytest

from mlb_model.handlers import api as api_handler


@pytest.fixture
def fake_payload():
    return {
        "generated_at": "2026-05-03T15:00:00+00:00",
        "date": "2026-05-03",
        "count": 1,
        "games": [{"game_pk": 1}],
    }


def _event(method: str, path: str) -> dict:
    return {"httpMethod": method, "path": path}


def test_health_check_returns_ok(monkeypatch):
    resp = api_handler.handler(_event("GET", "/health"), None)
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"]) == {"ok": True}


def test_predictions_returns_payload_when_present(monkeypatch, fake_payload):
    monkeypatch.setattr(api_handler, "read_latest", lambda: fake_payload)
    resp = api_handler.handler(_event("GET", "/predictions"), None)
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"]) == fake_payload


def test_predictions_503_when_cache_empty(monkeypatch):
    monkeypatch.setattr(api_handler, "read_latest", lambda: None)
    resp = api_handler.handler(_event("GET", "/predictions"), None)
    assert resp["statusCode"] == 503


def test_dated_predictions_validates_format(monkeypatch):
    monkeypatch.setattr(api_handler, "read_for_date", lambda d: None)
    resp = api_handler.handler(_event("GET", "/predictions/not-a-date"), None)
    assert resp["statusCode"] == 400


def test_dated_predictions_404_when_missing(monkeypatch):
    monkeypatch.setattr(api_handler, "read_for_date", lambda d: None)
    resp = api_handler.handler(_event("GET", "/predictions/2026-05-03"), None)
    assert resp["statusCode"] == 404


def test_dated_predictions_returns_archive(monkeypatch, fake_payload):
    monkeypatch.setattr(api_handler, "read_for_date", lambda d: fake_payload)
    resp = api_handler.handler(_event("GET", "/predictions/2026-05-03"), None)
    assert resp["statusCode"] == 200
    assert json.loads(resp["body"]) == fake_payload


def test_unknown_route_returns_404():
    resp = api_handler.handler(_event("GET", "/nope"), None)
    assert resp["statusCode"] == 404


def test_non_get_method_rejected():
    resp = api_handler.handler(_event("POST", "/predictions"), None)
    assert resp["statusCode"] == 405


def test_http_api_v2_event_shape(monkeypatch, fake_payload):
    """API Gateway HTTP API v2 events use a different shape."""
    monkeypatch.setattr(api_handler, "read_latest", lambda: fake_payload)
    event = {
        "rawPath": "/predictions",
        "requestContext": {"http": {"method": "GET", "path": "/predictions"}},
    }
    resp = api_handler.handler(event, None)
    assert resp["statusCode"] == 200
