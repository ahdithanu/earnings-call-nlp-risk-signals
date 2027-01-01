"""Pull earnings-call transcripts from Alpha Vantage (EARNINGS_CALL_TRANSCRIPT).

The direct-from-API ingestion path: where the two Hugging Face datasets
update on their maintainers' cadence, this endpoint serves a transcript
days after the call. It feeds the SAME artifact — scripts/build_rag_index.py
picks up the cache written here as a third chunk source (rag/av.py) that
fills (ticker, quarter) pairs the dataset sources don't cover yet.

Built around Alpha Vantage's rate limits (free tier ~25 requests/day):

  - every attempt is recorded in an append-only cache
    (data/av_transcripts/av_transcripts.jsonl.gz, latest record per pair
    wins); successful fetches are never re-requested, failed/empty ones
    retry after RETRY_DAYS, so coverage ACCUMULATES across weekly runs —
    the same resumable pattern as the price fetcher
  - at most AV_TRANSCRIPT_BUDGET requests per run (default 25), spaced
    AV_SECONDS_BETWEEN apart (default 12s ≈ the free tier's 5/min);
    a rate-limit notice stops the run immediately, keeping what it has
  - never-attempted pairs are fetched before stale retries, so the tail
    of the alphabet is not starved

The workflow seeds the cache from the rolling `rag-index` release and
re-uploads it after the run, so state survives between ephemeral runners.

Quarter semantics: the API's ``quarter`` parameter is the FISCAL quarter,
so the fetcher shifts each ticker's request window by its fiscal-calendar
offset (av_signals.fiscal_offsets, learned from the panel). Without the
shift, companies whose fiscal year runs ahead of the calendar never get
their newest calls requested — NVDA's fiscal 2027Q1-Q3 calls all happened
in calendar 2026, labels a calendar window would not generate until 2027.

Usage:  ALPHAVANTAGE_API_KEY=... python -m scripts.fetch_av_transcripts
        [--budget N] [--cache data/av_transcripts/av_transcripts.jsonl.gz]
"""

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from earnings_signals.av_signals import fiscal_offsets, qidx, qlabel
from earnings_signals.price_providers import ALPHAVANTAGE_URL
from earnings_signals.rag.av import parse_av_response

PANEL = "data/processed/sp500_uncertainty_features.parquet"
CACHE = "data/av_transcripts/av_transcripts.jsonl.gz"
RETRY_DAYS = 7
# Six labels reach back ~18 months: after the primary transcript source died
# in May 2026, fiscal 2026Q1-Q3 pairs fell out of the old two-label window
# and were never retried. Never-attempted pairs still go first, so widening
# the window backfills history without starving fresh quarters.
N_QUARTER_LABELS = 6
N_CALIBRATION = 40  # panel-era calls fetched once to calibrate density scale
# Earnings season opens ~2 weeks into a quarter (the big banks mid-January).
# Before that, every request for the current quarter's calls is a guaranteed
# empty — on 2027-01-01 a whole day's free-tier budget (25) went to empties
# while available calls from the previous quarter waited behind them.
MIN_DAYS_INTO_QUARTER = 14


def quarter_labels(today: datetime, n: int = N_QUARTER_LABELS) -> list[str]:
    """The n most recent calendar-quarter labels whose calls can exist,
    newest first. The current quarter joins only once it is
    MIN_DAYS_INTO_QUARTER old; before that no company has reported in it,
    so requesting it just burns the daily budget on empties."""
    year, q = today.year, (today.month - 1) // 3 + 1
    quarter_start = datetime(year, (q - 1) * 3 + 1, 1, tzinfo=today.tzinfo)
    if (today - quarter_start).days < MIN_DAYS_INTO_QUARTER:
        q -= 1
        if q == 0:
            year, q = year - 1, 4
    out = []
    for _ in range(n):
        out.append(f"{year}Q{q}")
        q -= 1
        if q == 0:
            year, q = year - 1, 4
    return out


def calibration_pairs(panel: pd.DataFrame, n: int = N_CALIBRATION) -> list[tuple[str, str]]:
    """Deterministic (ticker, FISCAL quarter) pairs inside the panel, used to
    put Alpha Vantage densities on the panel's scale (see
    earnings_signals/av_signals.py). Each ticker's most recent qa-isolated
    panel call is used (newest = best transcript availability at the API);
    tickers with the longest usable history first, alphabetical tie-break.
    One-time cost: each pair is fetched once and cached forever."""
    usable = panel[panel["qa_isolated"] & panel["datafqtr"].notna()]
    depth = usable.groupby("ticker").size()
    ranked = sorted(depth.index, key=lambda t: (-int(depth[t]), t))[:n]
    last_fq = usable.sort_values(["ticker", "year", "quarter"]).groupby("ticker")["datafqtr"].last()
    return [(t, str(last_fq[t])) for t in ranked]


def load_cache(path: Path) -> dict[tuple[str, str], dict]:
    """Latest cache record per (symbol, quarter)."""
    records: dict[tuple[str, str], dict] = {}
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                records[(rec["symbol"], rec["quarter"])] = rec
    return records


def select_targets(
    tickers: list[str],
    labels: list[str],
    cache: dict[tuple[str, str], dict],
    now: datetime,
    calibration: list[tuple[str, str]] | None = None,
    offsets: dict[str, int] | None = None,
) -> list[tuple[str, str]]:
    """Pairs worth requesting: unfetched calibration pairs first (they gate
    the watchlist layer), then never-attempted fresh pairs, then stale
    retries.

    ``labels`` are CALENDAR quarters (when the calls happened); the API
    wants FISCAL labels, so with ``offsets`` (av_signals.fiscal_offsets:
    qidx(datacqtr) - qidx(datafqtr) per ticker) each ticker's requested
    label is shifted to the fiscal quarter its call in that calendar
    quarter reports. A ticker the panel can't place uses the offsets'
    modal value (+1: calendar-aligned, reporting the quarter just ended).
    """
    retry_before = (now - timedelta(days=RETRY_DAYS)).strftime("%Y-%m-%d")

    def wanted(t: str, label: str, retry_ok: bool) -> bool:
        rec = cache.get((t, label))
        if rec is None:
            return True
        return retry_ok and rec["status"] != "ok" and rec["fetched"] < retry_before

    default_offset = 1
    if offsets:
        default_offset = Counter(offsets.values()).most_common(1)[0][0]

    cal = [(t, lb) for t, lb in (calibration or []) if wanted(t, lb, retry_ok=True)]
    fresh: list[tuple[str, str]] = []
    stale: list[tuple[str, str]] = []
    for label in labels:  # newest quarter first — freshness is the point
        for t in tickers:
            fiscal = label
            if offsets is not None:
                fiscal = qlabel(qidx(label) - offsets.get(t, default_offset))
            rec = cache.get((t, fiscal))
            if rec is None:
                fresh.append((t, fiscal))
            elif rec["status"] != "ok" and rec["fetched"] < retry_before:
                stale.append((t, fiscal))
    seen = set(cal)
    out = cal + [p for p in fresh + stale if p not in seen and not seen.add(p)]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--budget", type=int, default=int(os.environ.get("AV_TRANSCRIPT_BUDGET", 25))
    )
    parser.add_argument(
        "--sleep", type=float, default=float(os.environ.get("AV_SECONDS_BETWEEN", 12))
    )
    parser.add_argument("--cache", default=CACHE)
    args = parser.parse_args()

    api_key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not api_key:
        print("ALPHAVANTAGE_API_KEY is not set — nothing fetched (not an error)")
        return 0

    tickers = sorted(pd.read_parquet(PANEL, columns=["ticker"])["ticker"].unique())
    panel = pd.read_parquet(
        PANEL, columns=["ticker", "year", "quarter", "qa_isolated", "datacqtr", "datafqtr"]
    )
    now = datetime.now(UTC)
    cache_path = Path(args.cache)
    cache = load_cache(cache_path)
    targets = select_targets(
        list(tickers),
        quarter_labels(now),
        cache,
        now,
        calibration=calibration_pairs(panel),
        offsets=fiscal_offsets(panel),
    )
    print(f"cache: {len(cache)} records; eligible targets: {len(targets)}; budget: {args.budget}")

    new_records: list[dict] = []
    counts = {"ok": 0, "empty": 0, "error": 0}
    for i, (symbol, label) in enumerate(targets[: args.budget]):
        if i:
            time.sleep(args.sleep)
        try:
            resp = requests.get(
                ALPHAVANTAGE_URL,
                params={
                    "function": "EARNINGS_CALL_TRANSCRIPT",
                    "symbol": symbol,
                    "quarter": label,
                    "apikey": api_key,
                },
                timeout=60,
            )
            result = parse_av_response(resp.json())
        except (requests.RequestException, ValueError) as exc:
            result = parse_av_response({"Error Message": f"request failed: {exc}"})
        if result.status == "rate_limited":
            print(f"rate limited after {i} requests ({result.detail}) — stopping, cache kept")
            break
        rec = {
            "symbol": symbol,
            "quarter": label,
            "fetched": now.strftime("%Y-%m-%d"),
            "status": result.status,
        }
        if result.status == "ok":
            rec["turns"] = result.turns
        else:
            rec["detail"] = result.detail
        new_records.append(rec)
        counts[result.status] += 1
        print(
            f"  {symbol} {label}: {result.status}"
            + (f" ({len(result.turns)} turns)" if result.turns else "")
        )

    if new_records:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(cache_path, "at", encoding="utf-8") as f:
            for rec in new_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    merged = load_cache(cache_path)
    print(
        f"this run: {counts['ok']} transcripts, {counts['empty']} empty, {counts['error']} errors; "
        f"cache now {sum(1 for r in merged.values() if r['status'] == 'ok')} transcripts "
        f"/ {len(merged)} attempted pairs"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
