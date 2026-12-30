"""Fetch post-earnings-call price drift for the S&P 500 panel (v2: price outcomes).

Pulls each panel ticker's daily closes and computes the post-call return over
two horizons (earnings_signals/price_drift.py) into
data/processed/price_outcomes.parquet.

The provider is pluggable (earnings_signals/price_providers.py):
- FMP_API_KEY set -> Financial Modeling Prep (bulk; one run does the whole
  panel in minutes; needs a plan with historical-chart access).
- MASSIVE_API_KEY set, or PRICE_PROVIDER=massive in a cloud session whose
  network proxy injects the key -> Massive (formerly Polygon.io) adjusted
  daily bars. Free tier: 5 requests/min and a two-year history window, so
  it refreshes open windows and new calls, never the 2013+ backfill.
- otherwise      -> Stooq (keyless CSV, split/dividend-adjusted closes;
  IP-rate-limited, so runs are RESUMABLE and stop cleanly at the cap).
- ALPHAVANTAGE_API_KEY is honored only when forced with
  PRICE_PROVIDER=alphavantage: its free-tier cap is per-IP as well as per-key,
  so it never works from shared CI runners, and its free closes are unadjusted.
PRICE_PROVIDER (auto/fmp/stooq/alphavantage, default auto) forces the choice;
PRICE_MAX_TICKERS caps tickers per run (0 = no cap).

Resume semantics: a ticker is re-fetched when it has panel/recent calls not
yet in the parquet, or outcome rows still null although the full forward
window has since passed — so the same workflow both backfills and refreshes
new quarters as they complete.

Runs where there is a key and open egress — the price-outcomes GitHub Actions
workflow — not the restricted sandbox. The drift math and the provider parsing
are unit-tested; only the live network call is environment-dependent.
"""

import os
import sys
import time
from typing import Any

import pandas as pd
import requests

from earnings_signals.price_drift import drift_outcomes
from earnings_signals.price_providers import (
    ALPHAVANTAGE_URL,
    FMP_URL,
    FROM_DATE,
    MASSIVE_URL,
    STOOQ_URL,
    PremiumRequired,
    RateLimited,
    massive_from_date,
    parse_alphavantage,
    parse_fmp,
    parse_massive,
    parse_stooq,
    resolve_provider,
    stooq_symbol,
)

PANEL = "data/processed/sp500_uncertainty_features.parquet"
RECENT = "data/processed/recent_uncertainty_signals.parquet"
OUT = "data/processed/price_outcomes.parquet"
SLEEP_S = {"fmp": 0.2, "stooq": 0.6, "alphavantage": 1.0, "massive": 12.5}  # massive: 5 req/min
# A 63-trading-day window needs ~92 calendar days; past this, a null outcome
# means the fetch was incomplete, not that the window hasn't closed yet.
WINDOW_DONE_DAYS = 100


def fetch_fmp(ticker: str, api_key: str, to_date: str) -> tuple[list[str], list[float]]:
    """Ascending (dates, closes) for one ticker from FMP."""
    r = requests.get(
        FMP_URL,
        params={"symbol": ticker, "from": FROM_DATE, "to": to_date, "apikey": api_key},
        timeout=30,
    )
    r.raise_for_status()
    return parse_fmp(r.json())


def fetch_alphavantage(ticker: str, api_key: str) -> tuple[list[str], list[float]]:
    """Ascending (dates, closes) for one ticker from Alpha Vantage — the
    split/dividend-adjusted series, falling back to the free unadjusted daily
    series when the account lacks the premium endpoint."""

    def _call(function: str) -> Any:
        r = requests.get(
            ALPHAVANTAGE_URL,
            params={
                "function": function,
                "symbol": ticker,
                "outputsize": "full",
                "apikey": api_key,
            },
            timeout=30,
        )
        r.raise_for_status()
        return r.json()

    try:
        return parse_alphavantage(_call("TIME_SERIES_DAILY_ADJUSTED"))
    except PremiumRequired:
        return parse_alphavantage(_call("TIME_SERIES_DAILY"))


def fetch_massive(ticker: str, api_key: str | None, to_date: str) -> tuple[list[str], list[float]]:
    """Ascending (dates, closes) for one ticker from Massive's adjusted daily
    bars. The key is optional: in a cloud session the network proxy injects
    it, so the request is sent bare. The from-date is clamped to the free
    tier's two-year window; calls older than the first returned bar are
    skipped by the caller rather than overwritten with nulls."""
    params: dict[str, str] = {"adjusted": "true", "limit": "50000"}
    if api_key:
        params["apiKey"] = api_key
    url = (
        f"{MASSIVE_URL}/v2/aggs/ticker/{ticker}/range/1/day/{massive_from_date(to_date)}/{to_date}"
    )
    for attempt in range(4):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 429:  # minute cap: wait out the window and retry
            time.sleep(20)
            continue
        r.raise_for_status()
        try:
            return parse_massive(r.json())
        except RateLimited:
            if attempt == 3:
                raise
            time.sleep(20)
    raise RateLimited("massive: still throttled after retries")


def fetch_stooq(ticker: str, to_date: str) -> tuple[list[str], list[float]]:
    """Ascending (dates, closes) for one ticker from Stooq's keyless daily CSV.

    Short timeouts on purpose: Stooq tar-pits connections from IPs it
    dislikes (datacenter ranges included) — it accepts and then sends
    nothing — so a generous timeout turns a blocked run into hours of
    hanging instead of a quick, resumable failure.
    """
    r = requests.get(
        STOOQ_URL,
        params={
            "s": stooq_symbol(ticker),
            "i": "d",
            "d1": FROM_DATE.replace("-", ""),
            "d2": to_date.replace("-", ""),
        },
        timeout=(5, 15),
    )
    r.raise_for_status()
    return parse_stooq(r.text)


def main() -> None:
    fmp_key = os.environ.get("FMP_API_KEY")
    av_key = os.environ.get("ALPHAVANTAGE_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    try:
        provider = resolve_provider(
            os.environ.get("PRICE_PROVIDER", "auto"),
            bool(fmp_key),
            bool(av_key),
            massive_ok=bool(massive_key),
        )
    except ValueError as e:
        sys.exit(str(e))
    max_tickers = int(os.environ.get("PRICE_MAX_TICKERS", "0"))  # 0 = no cap
    print(f"provider: {provider}")

    panel = pd.read_parquet(PANEL)
    cols = ["ticker", "datacqtr", "year", "quarter", "earnings_date"]
    calls = panel.dropna(subset=["earnings_date"])[cols].drop_duplicates()
    if os.path.exists(RECENT):  # calibrated live layer: newest quarters
        recent = pd.read_parquet(RECENT).dropna(subset=["earnings_date"])[cols]
        calls = pd.concat([calls, recent], ignore_index=True).drop_duplicates(
            ["ticker", "datacqtr"], keep="first"
        )
    today = pd.Timestamp.utcnow().date()
    to_date = str(today + pd.Timedelta(days=1))

    # Resume + refresh: a ticker needs fetching when it has calls not yet in
    # the parquet, or rows still null although the forward window has closed
    # (the fetch ran before the window finished). Fully-covered tickers are
    # skipped, so coverage accumulates across rate-limited runs and new
    # quarters refresh as they complete.
    existing = pd.read_parquet(OUT) if os.path.exists(OUT) else None
    if existing is not None:
        have = set(zip(existing["ticker"], existing["datacqtr"], strict=True))
        missing = {
            t for t, q in zip(calls["ticker"], calls["datacqtr"], strict=True) if (t, q) not in have
        }
        window_done = pd.to_datetime(existing["earnings_date"]).dt.date < today - pd.Timedelta(
            days=WINDOW_DONE_DAYS
        )
        incomplete = set(existing.loc[existing["ret_fwd_q"].isna() & window_done, "ticker"])
        todo = sorted(missing | incomplete)
        print(
            f"resuming: {existing['ticker'].nunique()} tickers in {OUT}; "
            f"{len(missing)} with new calls, {len(incomplete)} with stale null outcomes"
        )
    else:
        todo = sorted(calls["ticker"].unique())
    if max_tickers:
        todo = todo[:max_tickers]

    rows: list[dict] = []
    ok = miss = 0
    stopped = False
    for ticker in todo:
        try:
            if provider == "fmp":
                dates, closes = fetch_fmp(ticker, fmp_key, to_date)
            elif provider == "massive":
                dates, closes = fetch_massive(ticker, massive_key, to_date)
            elif provider == "stooq":
                dates, closes = fetch_stooq(ticker, to_date)
            else:
                dates, closes = fetch_alphavantage(ticker, av_key)
        except RateLimited as e:
            print(f"rate limit reached at {ticker}: {e}")
            stopped = True
            break
        except PremiumRequired as e:
            # An entitlement refusal (wrong plan, revoked key) applies to the
            # whole run, not one ticker — stop instead of spamming failures.
            print(f"provider refused at {ticker}: {e}")
            stopped = True
            break
        except Exception as e:  # network hiccup on one ticker: skip, keep going
            print(f"  {ticker}: fetch failed ({e}); skipping")
            miss += 1
            continue
        if not dates:
            print(f"  {ticker}: no price data")
            miss += 1
            continue
        ok += 1
        for r in calls[calls["ticker"] == ticker].itertuples():
            # A provider with a bounded history window (Massive's free tier
            # serves two years) cannot price calls older than its first bar;
            # skip them so a null recomputation never overwrites a good
            # outcome row already in the parquet (merge keeps last).
            if str(r.earnings_date) < dates[0]:
                continue
            out = drift_outcomes(dates, closes, r.earnings_date)
            rows.append(
                {
                    "ticker": ticker,
                    "datacqtr": r.datacqtr,
                    "year": int(r.year),
                    "quarter": int(r.quarter),
                    "earnings_date": r.earnings_date,
                    **out,
                }
            )
        time.sleep(SLEEP_S.get(provider, 0.5))

    new = pd.DataFrame(rows)
    combined = pd.concat([existing, new], ignore_index=True) if existing is not None else new
    if combined.empty:
        sys.exit("no price rows fetched — check the key/provider and rate limits")
    combined = combined.drop_duplicates(["ticker", "datacqtr"], keep="last")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    combined.to_parquet(OUT, index=False)

    covered = combined["ticker"].nunique()
    total = calls["ticker"].nunique()
    print(
        f"tickers fetched this run: {ok} ok, {miss} missing"
        + (" (stopped on rate limit)" if stopped else "")
    )
    print(
        f"wrote {OUT}: {len(combined)} calls, {covered}/{total} tickers covered "
        f"({combined['ret_fwd_q'].notna().sum()} with next-quarter drift)"
    )
    if covered < total:
        print(
            f"incomplete: {total - covered} tickers remain — rerun to continue "
            "(free Alpha Vantage is ~25/day, so full coverage takes several days)"
        )


if __name__ == "__main__":
    main()
