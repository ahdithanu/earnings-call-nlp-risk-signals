"""Attack-shaped regression tests for /ask input bounds and the
generate budget (from the red-team pass)."""

import threading

from fastapi.testclient import TestClient

import earnings_signals.api as api_mod
from earnings_signals.api import app

client = TestClient(app)


def test_ask_rejects_giant_ticker_strings(monkeypatch):
    """10 x 5MB 'tickers' used to cost 12s of CPU per request (HTTP 200).
    A real ticker is at most ~6 characters; 13+ must be a 422."""
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    r = client.post("/ask", json={"question": "what about demand", "tickers": ["Z" * 13]})
    assert r.status_code == 422


def test_generate_budget_is_race_free(monkeypatch):
    """Concurrent spends must never exceed the cap: the old check-then-
    increment let simultaneous requests both pass before either spent."""
    monkeypatch.setenv("GENERATE_DAILY_CAP", "5")
    api_mod._generate_day = ""
    api_mod._generate_used = 0
    results = []

    def spend():
        try:
            api_mod._spend_generate_budget()
            results.append("ok")
        except Exception:
            results.append("blocked")

    threads = [threading.Thread(target=spend) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 5
