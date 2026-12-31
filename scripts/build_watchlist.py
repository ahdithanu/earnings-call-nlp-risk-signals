"""Where to look this quarter: the current season's most elevated hedging.

For every company that reported in the current earnings season (within
SEASON_DAYS of the freshest dated call), score its latest call's hedging
density against that company's own 2013+ history (z). The companies at the
top are diligence starting points — the measured finding of this project is
that elevated hedging foreshadows weaker fundamentals, not returns, so the
readout is framed as "read these filings first", never as trade signals.
The calmest extreme is kept too: tone that got *more* confident this season.

Each row carries evidence: the most hedge-dense sentences that executive
actually said on that call, from the committed RAG index.

Writes results/watchlist.json. Usage: python -m scripts.build_watchlist
"""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from earnings_signals.lexicon import load_uncertainty_terms
from scripts.analyze_sector_language import (
    MIN_QA_TOKENS,
    SAFE_HARBOR,
    SENT_SPLIT,
    TOKEN,
)

PANEL = "data/processed/sp500_uncertainty_features.parquet"
RECENT = "data/processed/recent_uncertainty_signals.parquet"
CHUNKS = "data/processed/rag_index/chunks.jsonl.gz"
LANG = "results/sector_language.json"
OUT = "results/watchlist.json"

SEASON_DAYS = 100  # a call this many days before the freshest counts as this season
MIN_HISTORY = 8  # calls needed for a stable own-history baseline
N_ELEVATED = 12
N_CALM = 6
QUOTES_PER_ROW = 2


def season_calls(recent: pd.DataFrame, days: int = SEASON_DAYS) -> tuple[pd.DataFrame, str]:
    """Latest call per ticker within the current season window.

    Returns (rows, as-of date). The window is anchored to the freshest dated
    call so the readout stays meaningful even when the pipeline lags."""
    r = recent.dropna(subset=["earnings_date"]).copy()
    r["earnings_date"] = pd.to_datetime(r["earnings_date"])
    asof = r["earnings_date"].max()
    r = r[r["earnings_date"] >= asof - pd.Timedelta(days=days)]
    r = r.sort_values("earnings_date").groupby("ticker").tail(1)
    return r, str(asof.date())


def collect_quotes(tickers: set[str], hedge_terms: set[str]) -> dict[str, list[dict]]:
    """One pass over the index: for each wanted ticker, the most hedge-dense
    executive sentences from its NEWEST indexed call. The index labels chunks
    by reported fiscal quarter while the signal rows use the calendar quarter
    of the call date, so "the ticker's latest chunks" is the correct join —
    both pipelines ingest the same most-recent transcript."""
    scored: dict[str, list] = defaultdict(list)
    latest: dict[str, tuple[int, int]] = {}
    for t in tickers:
        latest[t] = (0, 0)
    with gzip.open(CHUNKS, "rt", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            t = c["ticker"]
            if t not in latest:
                continue
            key = (c["year"], c["quarter"])
            if key > latest[t]:
                latest[t] = key
                scored[t] = []
            elif key < latest[t]:
                continue
            for sent in SENT_SPLIT.split(c["text"]):
                low = sent.lower()
                if SAFE_HARBOR.search(low) or not 80 <= len(sent) <= 300:
                    continue
                hits = hedge_terms.intersection(TOKEN.findall(low))
                if hits:
                    scored[t].append((len(hits), c.get("speaker", ""), sent.strip()))
    out: dict[str, list[dict]] = {}
    for t, rows in scored.items():
        rows.sort(key=lambda s: -s[0])
        picked, seen = [], set()
        for _, sp, text in rows:
            if text[:60] in seen:
                continue
            seen.add(text[:60])
            picked.append({"sp": sp.title(), "text": text})
            if len(picked) == QUOTES_PER_ROW:
                break
        out[t] = picked
    return out


def main() -> None:
    hedge_terms = load_uncertainty_terms()
    panel = pd.read_parquet(PANEL)
    panel = panel[panel["qa_isolated"] & (panel["total_tokens_qa"] >= MIN_QA_TOKENS)]
    stats = panel.groupby("ticker")["uncertainty_density_qa"].agg(["mean", "std", "count"])
    meta_cols = panel.drop_duplicates("ticker", keep="last").set_index("ticker")
    sector_of = meta_cols["sector"].to_dict()
    industry_of = meta_cols["industry"].to_dict()
    company_of = meta_cols["company"].to_dict()

    recent = pd.read_parquet(RECENT)
    recent = recent[recent["qa_isolated"] & (recent["total_tokens_qa"] >= MIN_QA_TOKENS)]
    rows, asof = season_calls(recent)
    rows = rows.join(stats, on="ticker")
    rows = rows[(rows["count"] >= MIN_HISTORY) & (rows["std"] > 0)].copy()
    rows["z"] = (rows["uncertainty_density_qa"] - rows["mean"]) / rows["std"]
    # This season's transcripts come from one source that measures density
    # systematically lower than the panel's source on the same quarters
    # (MEASURED: ~0.4-0.7 sigma gap in 2026Q1-Q2 where both appear). The
    # season median z absorbs that common offset plus the market-wide mood,
    # so zSeason says how a company stands against this season's field.
    season_median = float(rows["z"].median())
    rows["z_season"] = rows["z"] - season_median

    penalty = {}
    lang_path = Path(LANG)
    if lang_path.exists():
        for s in json.loads(lang_path.read_text(encoding="utf-8"))["sectors"]:
            if s.get("epsHeavy") is not None and s.get("epsCalm") is not None:
                penalty[s["name"]] = round(s["epsCalm"] - s["epsHeavy"], 2)

    def build(side: pd.DataFrame, quotes: dict[str, list[dict]]) -> list[dict]:
        out = []
        for r in side.itertuples():
            sector = sector_of.get(r.ticker)
            out.append(
                {
                    "t": r.ticker,
                    "co": company_of.get(r.ticker, r.company),
                    "sector": sector,
                    "industry": industry_of.get(r.ticker),
                    "date": str(r.earnings_date.date()),
                    "q": f"Q{int(r.quarter)} '{int(r.year) % 100:02d}",
                    "density": round(float(r.uncertainty_density_qa), 2),
                    "typical": round(float(r.mean), 2),
                    "z": round(float(r.z), 2),
                    "zSeason": round(float(r.z_season), 2),
                    "hist": int(r.count),
                    "penalty": penalty.get(sector),
                    "quotes": quotes.get(r.ticker, []),
                }
            )
        return out

    top = rows.nlargest(N_ELEVATED, "z")
    quotes = collect_quotes(set(top["ticker"]), hedge_terms)
    elevated = build(top, quotes)
    calm = build(rows.nsmallest(N_CALM, "z"), {})
    payload = {
        "asOf": asof,
        "seasonDays": SEASON_DAYS,
        "companiesScored": int(len(rows)),
        "seasonMedianZ": round(season_median, 2),
        "elevated": elevated,
        "calm": calm,
    }
    Path(OUT).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {OUT}: {len(rows)} companies scored this season (as of {asof})")
    for r in elevated:
        print(
            f"  {r['t']:<6} z={r['z']:>5} density={r['density']} vs {r['typical']} | {r['sector']}"
        )


if __name__ == "__main__":
    main()
