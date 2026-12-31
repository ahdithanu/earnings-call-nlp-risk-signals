"""Unit tests for the season-window logic in scripts/build_watchlist.py."""

import pandas as pd

from scripts.build_watchlist import season_calls


def _frame(rows):
    return pd.DataFrame(rows, columns=["ticker", "earnings_date", "uncertainty_density_qa"])


def test_season_window_anchors_to_freshest_call():
    r = _frame(
        [
            ("AAA", "2026-12-01", 1.0),
            ("BBB", "2026-10-15", 0.9),
            ("OLD", "2026-05-01", 0.8),  # outside 100 days of Dec 1
        ]
    )
    rows, asof = season_calls(r, days=100)
    assert asof == "2026-12-01"
    assert set(rows["ticker"]) == {"AAA", "BBB"}


def test_season_keeps_only_latest_call_per_ticker():
    r = _frame(
        [
            ("AAA", "2026-09-20", 0.5),
            ("AAA", "2026-12-01", 1.0),
        ]
    )
    rows, _ = season_calls(r, days=100)
    assert len(rows) == 1
    assert float(rows.iloc[0]["uncertainty_density_qa"]) == 1.0


def test_season_drops_undated_calls():
    r = _frame([("AAA", None, 1.0), ("BBB", "2026-12-01", 0.9)])
    rows, _ = season_calls(r, days=100)
    assert set(rows["ticker"]) == {"BBB"}
