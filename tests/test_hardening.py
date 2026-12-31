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


# ---------- attack-shaped regression tests (from the red-team pass) ----------


def test_spoofed_forwarded_header_cannot_reset_the_rate_limit(monkeypatch):
    """Direct exposure: X-Forwarded-For is attacker-writable and must be
    ignored — before the fix, rotating it gave a fresh bucket each time."""
    monkeypatch.delenv("TRUST_PROXY_FORWARDED", raising=False)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    body = {"text": "hello there"}
    # Fill the socket-peer bucket (it may carry hits from earlier tests).
    status = 200
    for _ in range(4):
        status = client.post("/score", json=body).status_code
        if status == 429:
            break
    assert status == 429
    # The attack: a fresh spoofed identity must NOT yield a fresh bucket.
    r = client.post("/score", json=body, headers={"X-Forwarded-For": "203.0.113.99"})
    assert r.status_code == 429


def test_behind_proxy_buckets_follow_the_rightmost_forwarded_hop(monkeypatch):
    """TRUST_PROXY_FORWARDED=1: the nearest proxy appends the real client,
    so the RIGHTMOST entry is the identity; attacker-prepended entries on
    the left must not matter. Without this mode every caller behind the
    proxy shares one bucket."""
    monkeypatch.setenv("TRUST_PROXY_FORWARDED", "1")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    body = {"text": "hello there"}
    # Same real client, attacker varies the left-hand garbage: one bucket.
    for i in range(2):
        r = client.post(
            "/score", json=body, headers={"X-Forwarded-For": f"6.6.6.{i}, 198.51.100.7"}
        )
        assert r.status_code == 200
    r = client.post("/score", json=body, headers={"X-Forwarded-For": "6.6.6.99, 198.51.100.7"})
    assert r.status_code == 429
    # A different real client gets its own bucket.
    r = client.post("/score", json=body, headers={"X-Forwarded-For": "198.51.100.8"})
    assert r.status_code == 200


def test_oversized_body_rejected_before_parsing(monkeypatch):
    """A 50MB POST used to be fully buffered and parsed before any check;
    now the Content-Length header is the gate."""
    monkeypatch.setenv("MAX_BODY_BYTES", "1000")
    r = client.post("/score", json={"text": "x" * 5000})
    assert r.status_code == 413
    assert "exceeds" in r.json()["detail"]


def test_post_without_content_length_is_refused(monkeypatch):
    monkeypatch.setenv("MAX_BODY_BYTES", "1000")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    r = client.post(
        "/score",
        content=iter([b'{"text": "hi"}']),  # chunked transfer: no Content-Length
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 411
