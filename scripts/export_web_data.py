"""Generate the self-contained web/index.html for the Uncertainty Explorer.

Renders web/index.template.html — a standalone, vanilla-JS static page — by
injecting the real panel data in place of the ``__EMBEDDED_DATA__`` token, so
the deployed page carries all of its data inline (no build step, no fetch).
The embedded object is ``{panel, companies}`` where each company is
``{ticker, name, quarters:[{label, density, eps|null}], r|null, latestLabel,
latestZ|null}``.

Choices, kept consistent with scripts/analyze_uncertainty_growth.py:
- quarters shown are those with an isolated Q&A of >= 500 tokens (density
  on a tiny or unsplit Q&A is noise, so it is not displayed either);
- eps is next-quarter TTM EPS growth, winsorized at the same panel 1%/99%
  bounds as the analysis; the newest quarter has no outcome yet and is
  emitted as null (the chart renders the density bar without an EPS dot);
- per-company r is the Pearson correlation of the plotted pairs (so the
  number always matches what the viewer sees), null under 12 pairs.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from earnings_signals.lexicon import load_uncertainty_terms

PARQUET = "data/processed/sp500_uncertainty_features.parquet"
RECENT = "data/processed/recent_uncertainty_signals.parquet"
PANEL_STATS = "results/panel_stats.json"
INSIGHTS_JSON = "data/processed/latest_insights.json"
PRICE_OUTCOMES = "data/processed/price_outcomes.parquet"
EPS_OUTCOMES = "data/processed/eps_outcomes.parquet"
SIGNALS_CSV = "results/latest_uncertainty_signals.csv"
SECTOR_LANG = "results/sector_language.json"
WATCHLIST = "results/watchlist.json"
TEMPLATE = "web/index.template.html"
OUT = "web/index.html"
EXPLORE_TEMPLATE = "web/explore.template.html"
EXPLORE_OUT = "web/explore.html"
DATA_TOKEN = "__EMBEDDED_DATA__"

MIN_QA_TOKENS = 500
MIN_PAIRS_FOR_R = 12
WINSOR_PCT = 0.01
N_DECILES = 10


def build_report_card(df: pd.DataFrame) -> tuple[dict | None, dict]:
    """Decile look-back: hedging intensity vs what happened next.

    Mirrors scripts/analyze_price_drift.py: calls with both a Q&A density and
    a price outcome, density z-scored WITHIN ticker over that merged set,
    returns winsorized 1/99. The return columns are shown relative to the
    same-calendar-quarter mean across covered calls — the descriptive analog
    of the regression's quarter fixed effects, so the table and the regression
    tell the same story. Returns (None, {}) (section hidden) when the price
    outcomes artifact is absent.

    Also returns a per-call lookup {(ticker, datacqtr): demeaned next-q return}
    so the Ask section's citation cards can show what happened after the
    specific cited call. The lookup is built over the FULL outcomes parquet
    (winsorized 1/99, demeaned within calendar quarter), not the density merge,
    so recent-layer calls — which have a realized price outcome before they
    have a realized EPS — still get their return.
    """
    if not os.path.exists(PRICE_OUTCOMES):
        return None, {}
    prices = pd.read_parquet(PRICE_OUTCOMES)
    dens = df[["ticker", "datacqtr", "uncertainty_density_qa", "eps_w"]].dropna(
        subset=["uncertainty_density_qa"]
    )
    m = prices.merge(dens, on=["ticker", "datacqtr"], how="inner")
    m["density_z"] = m.groupby("ticker")["uncertainty_density_qa"].transform(
        lambda s: (s - s.mean()) / s.std(ddof=0)
    )
    m = m.dropna(subset=["density_z", "ret_fwd_q", "ret_5d"])
    if len(m) < 1000:  # not enough coverage for a stable decile table
        return None, {}
    for c in ("ret_fwd_q", "ret_5d"):
        lo, hi = m[c].quantile([WINSOR_PCT, 1 - WINSOR_PCT])
        m[c] = m[c].clip(lo, hi)
        m[c + "_dm"] = m[c] - m.groupby("datacqtr")[c].transform("mean")
    m["decile"] = pd.qcut(m["density_z"], N_DECILES, labels=False) + 1
    rows = []
    for d, g in m.groupby("decile"):
        rows.append(
            {
                "d": int(d),
                "n": int(len(g)),
                "z": round(float(g["density_z"].mean()), 2),
                "eps": round(float(g["eps_w"].mean()), 2) if g["eps_w"].notna().any() else None,
                "ret": round(float(g["ret_fwd_q_dm"].mean()), 2),
                "ret5": round(float(g["ret_5d_dm"].mean()), 2),
            }
        )
    pl = prices.dropna(subset=["ret_fwd_q"]).copy()
    lo, hi = pl["ret_fwd_q"].quantile([WINSOR_PCT, 1 - WINSOR_PCT])
    pl["ret_w"] = pl["ret_fwd_q"].clip(lo, hi)
    pl["ret_dm"] = pl["ret_w"] - pl.groupby("datacqtr")["ret_w"].transform("mean")
    lookup = {(r.ticker, r.datacqtr): round(float(r.ret_dm), 1) for r in pl.itertuples()}
    return {"rows": rows, "n": int(len(m)), "tickers": int(m["ticker"].nunique())}, lookup


def build_screener(sector_by_ticker: dict) -> list | None:
    """Screener rows: every company's latest scored call (the watchlist CSV
    written by scripts/latest_signals.py), joined with its GICS sector so the
    page can slice by sector, z, direction of change, and freshness. None
    (section hidden) when the CSV hasn't been generated."""
    if not os.path.exists(SIGNALS_CSV):
        return None
    s = pd.read_csv(SIGNALS_CSV)
    rows = []
    for r in s.itertuples():
        rows.append(
            {
                "t": r.ticker,
                "co": str(r.company),
                "sec": sector_by_ticker.get(r.ticker, "—"),
                "q": str(r.quarter),
                "src": str(r.source),
                "behind": int(r.quarters_behind),
                "z": round(float(r.density_z), 2),
                "pct": round(float(r.density_pctile), 0),
                "chg": round(float(r.change_vs_prev_call), 2),
                "dens": round(float(r.density_qa), 2),
            }
        )
    return rows or None


def main() -> None:
    df = pd.read_parquet(PARQUET)
    df = df[df["qa_isolated"] & (df["total_tokens_qa"] >= MIN_QA_TOKENS)].copy()
    df = df.sort_values(["ticker", "year", "quarter"])

    lo, hi = df["eps_ttm_growth_next_q"].quantile([WINSOR_PCT, 1 - WINSOR_PCT])
    df["eps_w"] = df["eps_ttm_growth_next_q"].clip(lo, hi)

    # Reported-EPS outcomes (street basis, split-adjusted) for calls the
    # Compustat-based panel column no longer covers. Two join paths:
    # fiscal (ticker, year, quarter) for the recent layer, whose labels come
    # from the companies' own fiscal calendars (same convention as the
    # source), and call-date matching (±5 days) for panel rows, whose
    # datafqtr is Compustat's fiscal labeling and does NOT match company
    # fiscal labels for offset-fiscal-year companies.
    eps_fiscal_lk: dict[tuple[str, int, int], float] = {}
    eps_by_ticker_dates: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    if Path(EPS_OUTCOMES).exists():
        eo = pd.read_parquet(EPS_OUTCOMES).dropna(subset=["eps_ttm_growth_next_q"])
        for r in eo.itertuples():
            g_w = float(min(max(r.eps_ttm_growth_next_q, lo), hi))
            eps_fiscal_lk[(r.ticker, int(r.year), int(r.quarter))] = g_w
            if r.report_date:
                eps_by_ticker_dates.setdefault(r.ticker, []).append(
                    (pd.Timestamp(r.report_date), g_w)
                )
    call_dates = pd.read_parquet(PRICE_OUTCOMES, columns=["ticker", "datacqtr", "earnings_date"])
    call_date_lk = {
        (r.ticker, r.datacqtr): pd.Timestamp(r.earnings_date) for r in call_dates.itertuples()
    }

    def eps_fill_for_date(ticker: str, date: pd.Timestamp | None) -> float | None:
        events = eps_by_ticker_dates.get(ticker)
        if date is None or pd.isna(date) or not events:
            return None
        best = min(events, key=lambda e: abs((e[0] - date).days))
        return best[1] if abs((best[0] - date).days) <= 5 else None

    def eps_fill_by_date(ticker: str, datacqtr: str) -> float | None:
        return eps_fill_for_date(ticker, call_date_lk.get((ticker, datacqtr)))

    # Recent quarters (2025Q2+) from the calibrated live source. EPS outcomes
    # come from the reported-EPS lookup where realized; returns from prices.
    recent = pd.read_parquet(RECENT).sort_values(["ticker", "year", "quarter"])
    recent_by_ticker = dict(tuple(recent.groupby("ticker")))
    n_recent = 0

    # Built before the company loop so each quarter can carry its own
    # realized next-quarter return (demeaned vs the calendar-quarter mean).
    report_card, outcome_lookup = build_report_card(df)

    companies = []
    n_eps_fill = 0
    for ticker, g in df.groupby("ticker"):
        quarters = []
        for r in g.itertuples():
            if pd.isna(r.eps_w):
                eps = eps_fill_by_date(ticker, r.datacqtr)
                if eps is not None:
                    n_eps_fill += 1
            else:
                eps = float(r.eps_w)
            q = {
                "label": f"Q{int(r.quarter)} '{int(r.year) % 100:02d}",
                "density": round(float(r.uncertainty_density_qa), 2),
                "eps": None if eps is None else round(eps, 1),
            }
            ret = outcome_lookup.get((ticker, r.datacqtr))
            if ret is not None:
                q["ret"] = ret
            quarters.append(q)
        # append calibrated recent quarters (already strictly newer than the
        # panel's last quarter for this ticker; EPS not yet realized, but a
        # price outcome may be — the forward window closes in ~3 months)
        for r in recent_by_ticker.get(ticker, pd.DataFrame()).itertuples():
            ret = outcome_lookup.get((ticker, f"{int(r.year)}Q{int(r.quarter)}"))
            # Prefer the call-date join when the row carries a date (exact
            # even where a source's quarter labeling convention drifts);
            # fiscal-label join is the fallback for undated rows.
            eps = eps_fill_for_date(
                ticker, pd.Timestamp(r.earnings_date) if r.earnings_date else None
            )
            if eps is None:
                eps = eps_fiscal_lk.get((ticker, int(r.year), int(r.quarter)))
            if eps is not None:
                n_eps_fill += 1
            quarters.append(
                {
                    "label": f"Q{int(r.quarter)} '{int(r.year) % 100:02d}",
                    "density": round(float(r.uncertainty_density_qa), 2),
                    "eps": None if eps is None else round(eps, 1),
                    **({"ret": ret} if ret is not None else {}),
                }
            )
            n_recent += 1
        # within-company correlation over every plotted quarter with a
        # realized EPS outcome (panel and reported-EPS fills alike)
        pairs = [(q["density"], q["eps"]) for q in quarters if q["eps"] is not None]
        r_val = (
            round(float(np.corrcoef([p[0] for p in pairs], [p[1] for p in pairs])[0, 1]), 2)
            if len(pairs) >= MIN_PAIRS_FOR_R
            else None
        )
        # "hedging now" signal for the watchlist: the latest quarter's Q&A
        # density z-scored against this company's PRIOR quarters only (same
        # out-of-sample logic as scripts/latest_signals.py). None until a
        # company has enough history to define a norm.
        dens = [q["density"] for q in quarters]
        latest_z = None
        if len(dens) > MIN_PAIRS_FOR_R:
            prior = np.array(dens[:-1], dtype=float)
            sd = prior.std(ddof=0)
            if sd > 0:
                latest_z = round(float((dens[-1] - prior.mean()) / sd), 2)
        companies.append(
            {
                "ticker": ticker,
                "name": g["company"].iloc[-1],
                "quarters": quarters,
                "r": r_val,
                "latestLabel": quarters[-1]["label"],
                "latestZ": latest_z,
            }
        )

    # PANEL is derived, never hand-typed: the regression stats come from the
    # analysis (results/panel_stats.json), and the ticker count from the data
    # here. The explorer reads these, so a universe change needs no HTML edits.
    with open(PANEL_STATS, encoding="utf-8") as f:
        stats = json.load(f)
    panel = {
        "coefLow": stats["coefLow"],
        "coefHigh": stats["coefHigh"],
        "n": stats["n"],
        "tickers": len(companies),
        "p": stats["p"],
    }

    # Insight readouts (data/processed/latest_insights.json, built by
    # scripts/build_insights.py): embedded per ticker so selecting any
    # company shows its plain-English readout. Optional — the page renders
    # without them if the artifact hasn't been built.
    insights = {}
    if os.path.exists(INSIGHTS_JSON):
        with open(INSIGHTS_JSON, encoding="utf-8") as f:
            insights = json.load(f).get("insights", {})

    # Screener (optional: the page hides the section when the underlying
    # artifact is missing). The report card was built before the company loop.
    full = pd.read_parquet(PARQUET)
    sector_by_ticker = full.dropna(subset=["sector"]).groupby("ticker")["sector"].last().to_dict()
    screener = build_screener(sector_by_ticker)

    # Sector personas (scripts/analyze_sector_language.py): per-sector
    # outcomes after heavy vs calm hedging, plus what each sector hedges
    # about, mined from recent executive Q&A with example quotes. Optional —
    # the explorer hides the section when the artifact is missing.
    sector_lang = None
    if os.path.exists(SECTOR_LANG):
        with open(SECTOR_LANG, encoding="utf-8") as f:
            sector_lang = json.load(f)
    watchlist = None
    if os.path.exists(WATCHLIST):
        with open(WATCHLIST, encoding="utf-8") as f:
            watchlist = json.load(f)

    # Inject the data inline into the standalone template. json.dumps is safe
    # to embed in a <script>, except for "</" which could close the tag early.
    data_json = json.dumps(
        {
            "panel": panel,
            "companies": companies,
            "insights": insights,
            "reportCard": report_card,
            "screener": screener,
            "sectorLang": sector_lang,
            "watchlist": watchlist,
            # Hedging lexicon, embedded so the Ask section can highlight the
            # exact terms the signal counts inside cited transcript sentences.
            # (Display-only: the scorer's negation rule is not applied here.)
            "lex": sorted(load_uncertainty_terms()),
        },
        separators=(",", ":"),
    )
    # Escape EVERY "<" (JSON string escape, identical parse result): kills
    # </script> breakout and the <!--<script> double-escape parser quirk in
    # one move — transcript text is third-party data and lands in this blob.
    data_json = data_json.replace("<", "\\u003c")
    for template_path, out_path in ((TEMPLATE, OUT), (EXPLORE_TEMPLATE, EXPLORE_OUT)):
        with open(template_path, encoding="utf-8") as f:
            template = f.read()
        if DATA_TOKEN not in template:
            raise ValueError(f"{template_path} is missing the {DATA_TOKEN} injection token")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(template.replace(DATA_TOKEN, data_json))
    n_q = sum(len(c["quarters"]) for c in companies)
    print(
        f"wrote {OUT}: {len(companies)} companies, {n_q} quarters "
        f"({n_recent} recent), eps winsorized at [{lo:.1f}, {hi:.1f}], "
        f"{n_eps_fill} quarters filled from reported EPS"
    )
    print(
        "report card: "
        + (
            f"{report_card['n']} calls, {report_card['tickers']} tickers"
            if report_card
            else "skipped (no price outcomes)"
        )
    )
    print("screener: " + (f"{len(screener)} rows" if screener else "skipped (no signals csv)"))
    if report_card:
        for r in report_card["rows"]:
            print(
                f"  D{r['d']:>2} z={r['z']:+.2f} n={r['n']:>4} eps={r['eps']:+.2f} ret_q={r['ret']:+.2f} ret_5d={r['ret5']:+.2f}"
            )


if __name__ == "__main__":
    main()
