"""Tests for earnings_signals/hardening.py (auth, rate limit, logging).

The middleware reads env per request, so monkeypatch.setenv works
against the already-imported app.
"""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from earnings_signals.api import app
from earnings_signals.hardening import SlidingWindowLimiter

client = TestClient(app)
BODY = {"text": "We remain uncertain about demand. Operator: Q&A."}


@pytest.fixture(autouse=True)
def _open_mode(monkeypatch):
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")  # off unless a test sets it


def test_open_demo_mode_needs_no_key():
    assert client.post("/score", json=BODY).status_code == 200


def test_post_requires_key_when_configured(monkeypatch):
    monkeypatch.setenv("API_KEYS", "sk-one, sk-two")
    assert client.post("/score", json=BODY).status_code == 401
    assert client.post("/score", json=BODY, headers={"X-API-Key": "wrong"}).status_code == 401
    for key in ("sk-one", "sk-two"):
        r = client.post("/score", json=BODY, headers={"X-API-Key": key})
        assert r.status_code == 200


def test_get_endpoints_stay_open_with_keys_configured(monkeypatch):
    monkeypatch.setenv("API_KEYS", "sk-one")
    assert client.get("/healthz").status_code == 200


def test_rate_limit_429_with_retry_after(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "3")
    codes = [client.post("/score", json=BODY).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and set(codes[3:]) == {429}
    r = client.post("/score", json=BODY)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1


def test_rate_limit_only_gates_posts(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    client.post("/score", json=BODY)  # spend the budget
    for _ in range(3):
        assert client.get("/healthz").status_code == 200


def test_sliding_window_recovers():
    lim = SlidingWindowLimiter()
    assert lim.check("ip", limit=2, now=100.0) is None
    assert lim.check("ip", limit=2, now=100.1) is None
    wait = lim.check("ip", limit=2, now=100.2)
    assert wait is not None and 59 < wait <= 60
    assert lim.check("ip", limit=2, now=161.0) is None  # window slid


def test_access_log_is_structured_and_bodyless(caplog):
    secret = "the CEO said something confidential"
    with caplog.at_level(logging.INFO, logger="earnings_signals.access"):
        client.post("/score", json={"text": secret})
    records = [r.message for r in caplog.records if r.name == "earnings_signals.access"]
    assert records, "expected one access-log line"
    entry = json.loads(records[-1])
    assert entry["method"] == "POST" and entry["path"] == "/score"
    assert entry["status"] == 200 and "duration_ms" in entry
    assert secret not in records[-1]  # bodies never reach the log
