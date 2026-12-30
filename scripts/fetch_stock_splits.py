"""Snapshot stock splits for the ticker universe into a reference file.

Source: Massive's splits endpoint (api.massive.com, the former Polygon.io).
The API key is injected by the session's network proxy, so the script sends
no credentials itself; run it from an environment that holds the key. The
output is committed, so consumers (build_eps_outcomes, CI) never need the
key — they read the snapshot.

Why this exists: the brokerage EPS feed behind eps_outcomes.parquet is
sometimes only PARTIALLY split-adjusted (history before some fiscal quarter
left at the pre-split share basis). build_eps_outcomes.py uses this file as
ground truth to verify adjustment around each known split and rescale or
drop inconsistent history, instead of relying purely on a shape heuristic.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

BASE = "https://api.massive.com/v3/reference/splits"
WINDOW_START = "2022-01-01"  # margin before the EPS feed's 2023Q4 data start
OUT = Path("data/reference/stock_splits.json")
EPS_OUTCOMES = Path("data/processed/eps_outcomes.parquet")
PANEL = Path("data/processed/sp500_uncertainty_features.parquet")


def universe() -> set[str]:
    tickers: set[str] = set()
    for path, col in ((PANEL, "ticker"), (EPS_OUTCOMES, "ticker")):
        if path.exists():
            tickers |= set(pd.read_parquet(path, columns=[col])[col].unique())
    if not tickers:
        sys.exit("no ticker universe found (panel/eps parquets missing)")
    return tickers


def fetch_all() -> list[dict]:
    rows: list[dict] = []
    url = f"{BASE}?execution_date.gte={WINDOW_START}&limit=1000&sort=execution_date&order=asc"
    while url:
        resp = requests.get(url, timeout=60)
        if resp.status_code == 429:  # free tier: ~5 requests/min
            time.sleep(20)
            continue
        resp.raise_for_status()
        body = resp.json()
        if body.get("status") != "OK":
            sys.exit(f"splits API error: {body}")
        rows.extend(body.get("results", []))
        url = body.get("next_url")
    return rows


def main() -> int:
    tickers = universe()
    rows = [
        {
            "ticker": r["ticker"],
            "execution_date": r["execution_date"],
            "split_from": r["split_from"],
            "split_to": r["split_to"],
        }
        for r in fetch_all()
        if r["ticker"] in tickers
    ]
    rows.sort(key=lambda r: (r["ticker"], r["execution_date"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "as_of": date.today().isoformat(),
                "source": "massive",
                "window_start": WINDOW_START,
                "splits": rows,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"wrote {OUT}: {len(rows)} splits across {len({r['ticker'] for r in rows})} tickers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
