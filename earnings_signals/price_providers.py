"""Pluggable historical-price providers for the post-call drift fetch.

Three providers behind one interface (ticker -> ascending ``(dates, closes)``):

- **Financial Modeling Prep** (``fmp``): bulk-friendly — one plan pulls the
  whole S&P 500 in minutes, split-adjusted closes. Needs a plan with
  historical-chart access.
- **Stooq** (``stooq``): keyless CSV download, split/dividend-adjusted daily
  closes. No API key to manage, but the endpoint rate-limits by IP (a daily
  hits cap served as an HTML notice) and refuses some networks outright, so
  runs are resumable and stop cleanly at the cap.
- **Alpha Vantage** (``alphavantage``): useful when that is the key you hold,
  but the WORST fit for GitHub Actions: the free tier's ~25 requests/day cap
  is enforced per IP as well as per key, and hosted runners share IPs, so the
  cap is usually already spent. It also returns UNADJUSTED closes (a split
  inside a return window distorts it); the adjusted series needs a premium
  plan, so the fetcher asks for adjusted and falls back to unadjusted.

The drift math (``price_drift.py``) is provider-agnostic; only the fetch and
parse differ. This module holds the pure, unit-tested pieces — response
parsing and provider selection — with no network dependency; the thin HTTP
call lives in scripts/fetch_prices.py (network stays out of the typed package).
"""

import datetime as _dt
from typing import Any

FROM_DATE = "2013-01-01"
FMP_URL = "https://financialmodelingprep.com/stable/historical-price-eod/light"
ALPHAVANTAGE_URL = "https://www.alphavantage.co/query"
STOOQ_URL = "https://stooq.com/q/d/l/"
MASSIVE_URL = "https://api.massive.com"
# Massive's free tier serves exactly two years of history; stay inside it
# with a month of margin so a request never straddles the entitlement edge.
MASSIVE_LOOKBACK_DAYS = 23 * 30

PROVIDERS = ("fmp", "stooq", "alphavantage", "massive")


class RateLimited(Exception):
    """A provider signalled its rate limit; the caller stops and keeps whatever
    it has fetched so far (Alpha Vantage's free tier is ~25 requests/day)."""


class PremiumRequired(Exception):
    """The requested Alpha Vantage function needs a premium plan; the caller
    falls back to the free (unadjusted) daily series."""


def _to_series(pairs: list[tuple[str, float]]) -> tuple[list[str], list[float]]:
    """Sort (date, close) pairs ascending and split into aligned lists.

    ISO date strings sort chronologically, so a plain string sort is correct.
    """
    pairs.sort()
    return [d for d, _ in pairs], [c for _, c in pairs]


def parse_fmp(payload: Any) -> tuple[list[str], list[float]]:
    """(dates, closes) from an FMP ``historical-price-eod/light`` payload."""
    if not isinstance(payload, list) or not payload:
        return [], []
    return _to_series([(row["date"], float(row["price"])) for row in payload])


def parse_alphavantage(payload: Any) -> tuple[list[str], list[float]]:
    """(dates, closes) from an Alpha Vantage ``TIME_SERIES_DAILY[_ADJUSTED]``
    payload, preferring the adjusted close.

    Alpha Vantage returns throttle and premium notices as plain-text messages
    under ``Note``/``Information`` rather than an HTTP error. The daily-cap
    message mentions *premium* too, so rate-limit indicators are checked first.
    """
    if not isinstance(payload, dict):
        return [], []
    note = payload.get("Note") or payload.get("Information")
    if isinstance(note, str):
        low = note.lower()
        rate_markers = ("rate limit", "call frequency", "requests per day", "25 requests")
        if any(marker in low for marker in rate_markers):
            raise RateLimited(note)
        if "premium" in low:
            raise PremiumRequired(note)
    if "Error Message" in payload:  # unknown symbol
        return [], []
    series = payload.get("Time Series (Daily)")
    if not isinstance(series, dict) or not series:
        return [], []
    pairs: list[tuple[str, float]] = []
    for date, row in series.items():
        if not isinstance(row, dict):
            continue
        close = row.get("5. adjusted close") or row.get("4. close")
        if close is not None:
            pairs.append((date, float(close)))
    return _to_series(pairs)


def stooq_symbol(ticker: str) -> str:
    """Map a US ticker to Stooq's symbol form: lowercase, class-share dots as
    hyphens, ``.us`` suffix (``BRK.B`` -> ``brk-b.us``)."""
    return ticker.lower().replace(".", "-") + ".us"


def parse_stooq(text: str) -> tuple[list[str], list[float]]:
    """(dates, closes) from a Stooq daily-CSV download
    (``Date,Open,High,Low,Close,Volume``; closes split/dividend-adjusted).

    Stooq serves its daily-hits cap and refusals as HTML/plain-text bodies
    with a 200 status, so the body is inspected rather than the status code.
    """
    if not isinstance(text, str) or not text.strip():
        return [], []
    low = text[:500].lower()
    if "exceeded the daily hits limit" in low or "przekroczony dzienny limit" in low:
        raise RateLimited("stooq daily hits limit reached")
    lines = text.strip().splitlines()
    if not lines[0].lower().startswith("date,"):  # "No data", HTML error page, ...
        return [], []
    pairs: list[tuple[str, float]] = []
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) < 5:
            continue
        try:
            pairs.append((parts[0], float(parts[4])))
        except ValueError:
            continue
    return _to_series(pairs)


def massive_from_date(to_date: str) -> str:
    """Start date for a Massive bars request: the later of the panel's
    FROM_DATE and the free tier's two-year entitlement window."""
    floor = _dt.date.fromisoformat(to_date) - _dt.timedelta(days=MASSIVE_LOOKBACK_DAYS)
    return max(FROM_DATE, floor.isoformat())


def parse_massive(payload: Any) -> tuple[list[str], list[float]]:
    """(dates, closes) from a Massive ``/v2/aggs/ticker/.../range/1/day``
    payload (``results[].t`` ms-epoch, ``results[].c`` close; adjusted=true
    requested, so closes are split-adjusted).

    Entitlement refusals (plan timeframe, unentitled dataset) arrive as JSON
    with HTTP 200-ish semantics; minute-cap refusals name the request rate.
    """
    if not isinstance(payload, dict):
        return [], []
    status = payload.get("status")
    if status == "ERROR" or status == "NOT_AUTHORIZED":
        msg = str(payload.get("error") or payload.get("message") or "")
        if "requests per minute" in msg.lower() or "rate" in msg.lower():
            raise RateLimited(msg)
        raise PremiumRequired(msg or f"massive refused the request ({status})")
    pairs = []
    for row in payload.get("results") or []:
        d = _dt.date.fromtimestamp(row["t"] / 1000).isoformat()
        pairs.append((d, float(row["c"])))
    return _to_series(pairs)


def resolve_provider(
    preference: str, has_fmp: bool, has_alphavantage: bool, massive_ok: bool = False
) -> str:
    """Choose a provider from a preference and which API keys are present.

    ``preference`` is ``auto`` or a provider name. ``auto`` prefers FMP
    (bulk-friendly) when its key exists, then Massive when available
    (``massive_ok``: a MASSIVE_API_KEY, or a proxy that injects one), else
    keyless Stooq; Alpha Vantage is never auto-chosen (its free-tier cap is
    per-IP and usually already spent on shared CI runners — ask for it
    explicitly when it is the right key). Raises ValueError if the choice is
    impossible.

    ``massive`` is selectable even without a visible key: in a cloud session
    the network proxy holds the key and injects it per request, so the
    environment variable is absent by design.
    """
    pref = (preference or "auto").lower()
    if pref == "fmp":
        if not has_fmp:
            raise ValueError("PRICE_PROVIDER=fmp but FMP_API_KEY is not set")
        return "fmp"
    if pref == "stooq":
        return "stooq"  # keyless
    if pref == "massive":
        return "massive"  # key may be proxy-injected, so never require one
    if pref == "alphavantage":
        if not has_alphavantage:
            raise ValueError("PRICE_PROVIDER=alphavantage but ALPHAVANTAGE_API_KEY is not set")
        return "alphavantage"
    if pref != "auto":
        raise ValueError(
            f"unknown PRICE_PROVIDER {preference!r}; use auto/fmp/massive/stooq/alphavantage"
        )
    if has_fmp:
        return "fmp"
    return "massive" if massive_ok else "stooq"
