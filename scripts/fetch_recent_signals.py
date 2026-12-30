"""Extend the explorer with recent quarters (2025Q2+) from a live source.

The validated panel (data/processed/sp500_uncertainty_features.parquet, from
glopardo/sp500-earnings-transcripts) ends at 2025Q1. This script appends
newer company-quarters scored from Rogersurf/earnings-call-transcripts,
which runs through 2026, so the interactive explorer shows a current
signal instead of a static history.

IMPORTANT — this output feeds the EXPLORER ONLY. It never touches the
panel parquet, and the regression/analysis scripts remain single-source.
Two reasons the recent rows are kept separate:

  1. Different transcript source (Rogersurf scrapes Motley Fool) than the
     panel (Seeking Alpha), so Q&A uncertainty density sits on a slightly
     different scale — Rogersurf runs ~0.075 lower. Bolting it on raw would
     bias the within-company signal downward and manufacture a fake "hedging
     fell in 2025-2026" story. We CALIBRATE instead: fit an affine map
     (panel_density ~ a + b * rogersurf_density) on the company-quarters
     present in BOTH sources, then apply it. The two sources correlate 0.94
     on the overlap, so this is a scale alignment, not a fudge; the fit
     coefficients and overlap size are logged every run.
  2. Recent quarters have no realized next-quarter EPS yet, so they carry
     the density signal only (eps columns NaN) and render as density bars
     without an EPS point — the same treatment the panel's newest quarter
     already gets.

Only quarters strictly newer than each ticker's last panel quarter are
appended, so there is no cross-source double-counting. 5 of the 72 tickers
are absent from Rogersurf (ANSS, JNPR, MPWR, MSI, TXN) and simply keep
their existing end date.

Writes data/processed/recent_uncertainty_signals.parquet.

A SECOND live layer comes from the Alpha Vantage transcript cache
(data/av_transcripts/, accumulated by scripts/fetch_av_transcripts.py):
calls the dataset sources don't have yet. Same treatment, same honesty
rules — densities are calibrated onto the panel scale via same-call
overlap pairs (the fetcher pulls a fixed panel-era calibration set for
exactly this), fiscal labels are mapped to calendar quarters with the
per-ticker offset the panel itself implies, and the layer is SKIPPED
loudly when the calibration gate isn't met rather than shipped on the
wrong scale. Rogersurf rows win where both sources have the same call.
See earnings_signals/av_signals.py for the mechanics.
"""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
from datasets import load_dataset

from earnings_signals.av_signals import (
    calibrate,
    fiscal_offsets,
    fiscal_to_calendar,
    qa_text_from_av,
)
from earnings_signals.lexicon import load_uncertainty_terms
from earnings_signals.qa_extract import extract_qa
from earnings_signals.uncertainty import count_uncertainty

PANEL = "data/processed/sp500_uncertainty_features.parquet"
RECENT_DATASET = "Rogersurf/earnings-call-transcripts"
AV_CACHE = "data/av_transcripts/av_transcripts.jsonl.gz"
OUT = "data/processed/recent_uncertainty_signals.parquet"
CALIBRATION_OUT = "data/processed/recent_calibration.json"
MIN_QA_TOKENS = 500


def build_av_layer(
    panel: pd.DataFrame, lexicon: set, rogersurf_out: pd.DataFrame
) -> tuple[pd.DataFrame | None, object | None]:
    """Score the Alpha Vantage transcript cache into calibrated recent rows.

    Returns None (with a printed reason) when there is no cache or the
    calibration gate fails — the Rogersurf layer still ships either way.
    """
    path = Path(AV_CACHE)
    if not path.exists():
        print("\nalpha vantage: no transcript cache present — layer skipped")
        return None, None
    from scripts.fetch_av_transcripts import load_cache

    scored = []
    for (symbol, flabel), rec in sorted(load_cache(path).items()):
        if rec["status"] != "ok":
            continue
        qa = qa_text_from_av(rec["turns"])
        if qa is None:
            continue
        r = count_uncertainty(qa, lexicon)
        if r.total_tokens < MIN_QA_TOKENS or r.density is None:
            continue
        scored.append(
            {
                "ticker": symbol,
                "datafqtr": flabel,
                "dens_raw": r.density,
                "total_tokens_qa": r.total_tokens,
            }
        )
    if not scored:
        print("\nalpha vantage: cache holds no scorable transcripts — layer skipped")
        return None, None
    av = pd.DataFrame(scored)

    # ---- calibration on same-call overlap with the panel ------------------
    panel_fq = panel[["ticker", "datafqtr", "uncertainty_density_qa"]].dropna()
    overlap = av.merge(panel_fq, on=["ticker", "datafqtr"])
    cal = calibrate(overlap["dens_raw"], overlap["uncertainty_density_qa"])
    print(
        f"\nalpha vantage calibration overlap: {cal.n_overlap} calls"
        + (f", corr={cal.corr:.3f}" if cal.corr is not None else "")
    )
    if not cal.ok:
        print(f"alpha vantage layer SKIPPED: {cal.reason}")
        return None, cal
    print(f"panel_density ~ {cal.a:+.4f} + {cal.b:.4f} * av_density (n={cal.n_overlap})")
    av["uncertainty_density_qa"] = cal.a + cal.b * av["dens_raw"]

    # ---- fiscal -> calendar, panel watermark, rogersurf precedence --------
    offsets = fiscal_offsets(panel)
    company = panel.drop_duplicates("ticker").set_index("ticker")["company"]
    panel_qidx = panel["year"] * 4 + panel["quarter"] - 1
    last_panel = panel_qidx.groupby(panel["ticker"]).max()
    covered = {(r.ticker, int(r.year), int(r.quarter)) for r in rogersurf_out.itertuples()}
    # Report dates for AV rows, keyed by the RAW fiscal label (companies'
    # own fiscal calendars — the same convention Alpha Vantage's quarter
    # parameter and the brokerage earnings feed use, BEFORE the Compustat
    # offset conversion below). Gives AV calls a real earnings_date, which
    # feeds the freshness alarm, the screener, and price-outcome windows.
    report_dates: dict[tuple[str, str], str] = {}
    eps_path = Path("data/processed/eps_outcomes.parquet")
    if eps_path.exists():
        eo = pd.read_parquet(eps_path, columns=["ticker", "year", "quarter", "report_date"])
        report_dates = {
            (r.ticker, f"{int(r.year)}Q{int(r.quarter)}"): r.report_date
            for r in eo.itertuples()
            if r.report_date
        }
    rows = []
    for r in av.itertuples():
        if r.ticker not in offsets or r.ticker not in last_panel.index:
            continue
        year, quarter = fiscal_to_calendar(r.datafqtr, offsets[r.ticker])
        if year * 4 + quarter - 1 <= last_panel[r.ticker]:
            continue  # calibration rows and anything the panel already covers
        if (r.ticker, year, quarter) in covered:
            continue  # the Rogersurf layer already has this call
        rows.append(
            {
                "ticker": r.ticker,
                "company": str(company.get(r.ticker, r.ticker)),
                "year": year,
                "quarter": quarter,
                "datacqtr": f"{year}Q{quarter}",
                "earnings_date": report_dates.get((r.ticker, r.datafqtr)),
                "qa_isolated": True,
                "total_tokens_qa": int(r.total_tokens_qa),
                "uncertainty_density_qa": float(r.uncertainty_density_qa),
                "source": "alphavantage",
            }
        )
    print(f"alpha vantage layer: {len(rows)} new company-quarters appended")
    return pd.DataFrame(rows), cal


def score(text: str, lexicon: set[str]) -> tuple[float, int] | None:
    """Calibrated-input density for one transcript's Q&A, or None."""
    if not isinstance(text, str):
        return None
    qa = extract_qa(text)
    if qa is None:
        return None
    r = count_uncertainty(qa, lexicon)
    if r.total_tokens < MIN_QA_TOKENS:
        return None
    return r.density, r.total_tokens


def main() -> None:
    lexicon = load_uncertainty_terms()
    panel = pd.read_parquet(PANEL)
    universe = set(panel["ticker"].unique())
    # last calendar-quarter index present per ticker in the panel
    panel_qidx = panel["year"] * 4 + panel["quarter"] - 1
    last_panel = panel_qidx.groupby(panel["ticker"]).max()

    raw = load_dataset(RECENT_DATASET)["train"].to_pandas()
    df = raw[raw["ticker"].isin(universe)].copy()
    df["cd"] = pd.to_datetime(df["call_date"], errors="coerce", utc=True)
    df = df.dropna(subset=["cd"])
    df["year"] = df["cd"].dt.year
    df["quarter"] = df["cd"].dt.quarter  # calendar quarter, matches panel
    df["qidx"] = df["year"] * 4 + df["quarter"] - 1

    # one row per (ticker, calendar quarter); keep the longest transcript
    df["_len"] = df["transcript"].str.len()
    df = (
        df.sort_values("_len", ascending=False)
        .drop_duplicates(["ticker", "year", "quarter"])
        .reset_index(drop=True)
    )

    scored = df["transcript"].apply(lambda t: score(t, lexicon))
    df = df[scored.notna()].copy()
    df["dens_raw"] = [s[0] for s in scored[scored.notna()]]
    df["total_tokens_qa"] = [s[1] for s in scored[scored.notna()]]
    df["datacqtr"] = df["year"].astype(str) + "Q" + df["quarter"].astype(str)

    # ---- calibration on the cross-source overlap -------------------------
    panel_key = panel[["ticker", "datacqtr", "uncertainty_density_qa"]].dropna()
    overlap = df.merge(panel_key, on=["ticker", "datacqtr"])
    b, a = np.polyfit(overlap["dens_raw"], overlap["uncertainty_density_qa"], 1)
    r = np.corrcoef(overlap["dens_raw"], overlap["uncertainty_density_qa"])[0, 1]
    print(f"calibration overlap: {len(overlap)} company-quarters, corr={r:.3f}")
    print(f"panel_density ~ {a:+.4f} + {b:.4f} * rogersurf_density")
    df["uncertainty_density_qa"] = a + b * df["dens_raw"]

    # ---- keep only quarters strictly newer than the panel ----------------
    df["last_panel_qidx"] = df["ticker"].map(last_panel)
    recent = df[df["qidx"] > df["last_panel_qidx"]].copy()
    recent = recent.sort_values(["ticker", "year", "quarter"])

    out = pd.DataFrame(
        {
            "ticker": recent["ticker"],
            "company": recent["company"],
            "year": recent["year"].astype(int),
            "quarter": recent["quarter"].astype(int),
            "datacqtr": recent["datacqtr"],
            "earnings_date": recent["cd"].dt.strftime("%Y-%m-%d"),
            "qa_isolated": True,
            "total_tokens_qa": recent["total_tokens_qa"].astype(int),
            "uncertainty_density_qa": recent["uncertainty_density_qa"].astype(float),
            "source": "rogersurf",
        }
    )
    av, av_cal = build_av_layer(panel, lexicon, out)
    if av is not None and len(av):
        out = pd.concat([out, av], ignore_index=True).sort_values(["ticker", "year", "quarter"])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_parquet(OUT, index=False)

    # calibration metadata for downstream consumers (scripts/build_insights.py
    # applies the per-source affine to role densities of live-source calls)
    import json as _json

    cal_meta = {
        "note": "panel_density ~ a + b * source_density; fitted on same-call "
        "overlap pairs by scripts/fetch_recent_signals.py",
        "rogersurf": {"a": float(a), "b": float(b), "corr": float(r), "n": int(len(overlap))},
        "alphavantage": (
            {
                "a": float(av_cal.a),
                "b": float(av_cal.b),
                "corr": float(av_cal.corr),
                "n": int(av_cal.n_overlap),
            }
            if av_cal is not None and av_cal.ok
            else None
        ),
    }
    with open(CALIBRATION_OUT, "w", encoding="utf-8") as f:
        _json.dump(cal_meta, f, indent=1)
    print(f"wrote {CALIBRATION_OUT}")
    print(
        f"\nwrote {OUT}: {len(out)} recent company-quarters, "
        f"{out['ticker'].nunique()} tickers, "
        f"{out['datacqtr'].min()}–{out['datacqtr'].max()}"
    )
    print("newest quarter counts:")
    print(out["datacqtr"].value_counts().sort_index().tail(6).to_string())


if __name__ == "__main__":
    main()
