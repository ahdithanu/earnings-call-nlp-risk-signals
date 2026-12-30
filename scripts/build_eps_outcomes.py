"""Build next-quarter EPS outcomes for recent calls from earnings-report events.

Input: a directory of monthly JSON files (``YYYY-MM.json``), each the raw
``results`` array of earnings-report events pulled from the brokerage data
source in a Claude session (one entry per report event: symbol, fiscal
``year``/``quarter``, ``eps.actual``, ``report.date``). The provider
back-adjusts historical EPS for splits, so quarters within a ticker are on a
consistent per-share basis.

Output: ``data/processed/eps_outcomes.parquet`` with one row per
(ticker, fiscal year, fiscal quarter):

- ``eps_actual``   reported EPS for the quarter (street-adjusted basis)
- ``report_date``  when it was reported
- ``eps_ttm``      sum of this and the three preceding consecutive fiscal
                   quarters (null when any of the four is missing)
- ``eps_ttm_growth_next_q``  (ttm[q+1] - ttm[q]) / |ttm[q]| * 100 — the same
  formula the research panel uses for ``eps_ttm_growth_next_q`` (verified to
  reproduce the panel column to machine precision on its own levels)

The research panel's EPS is Compustat-derived; these actuals are the street
basis, so levels are not comparable across the two sources. Growth rates are
joined per-source only: the site never mixes a panel TTM level with a street
TTM level inside one growth number.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

OUT = Path("data/processed/eps_outcomes.parquet")
SPLITS = Path("data/reference/stock_splits.json")


def rescale_known_splits(df: pd.DataFrame, splits_path: Path) -> pd.DataFrame:
    """Repair partially split-adjusted history using known splits as ground truth.

    The feed is supposed to back-adjust EPS history for splits, but leaves
    SOME rows on the share basis of their report date — interleaved with
    correctly adjusted ones (observed on BKNG, ANET, AMCR, ...). For a row
    reported at date d, the stale hypothesis is exact: its value is off by
    P(d) = the product of the factors of every split executed after d. So
    each row is a binary choice — already adjusted (keep) or stale (divide
    by P(d)) — decided per row by which hypothesis sits closer (log scale)
    to classified-adjusted values of neighboring quarters.

    Rows are classified newest-first so references are always themselves
    adjusted. Rows with no usable reference, and tickers where P(d) falls
    inside (0.5, 2) — spinoff-style factors indistinguishable from earnings
    noise — are left alone for drop_stale_share_basis to judge.

    Splits come from scripts/fetch_stock_splits.py (a committed snapshot of
    Massive's splits endpoint).
    """
    if not splits_path.exists():
        print(f"no splits snapshot at {splits_path} — rescale skipped", file=sys.stderr)
        return df
    splits_by_ticker: dict[str, list[tuple[str, float]]] = {}
    for s in json.loads(splits_path.read_text())["splits"]:
        splits_by_ticker.setdefault(s["ticker"], []).append(
            (s["execution_date"], s["split_to"] / s["split_from"])
        )

    def pending_factor(ticker: str, report_date: str | None, grace_days: int = 0) -> float:
        """Product of factors of splits executed after this row's report.

        grace_days widens the window: a report filed shortly AFTER a split's
        execution can still carry a pre-split figure (observed on APH, whose
        quarter straddled the execution date), so it is tested as a stale
        candidate too — the hypothesis test decides.
        """
        p = 1.0
        for exec_date, f in splits_by_ticker.get(ticker, []):
            cutoff = (pd.Timestamp(exec_date) + pd.Timedelta(days=grace_days)).strftime("%Y-%m-%d")
            if report_date is None or report_date < cutoff:
                p *= f
        return p

    df = df.sort_values(["ticker", "year", "quarter"]).reset_index(drop=True)
    df["fqidx"] = df["year"] * 4 + (df["quarter"] - 1)
    n_by_ticker: dict[str, int] = {}
    for ticker, g in df.groupby("ticker"):
        if ticker not in splits_by_ticker:
            continue
        adjusted: dict[int, float] = {}  # fqidx -> classified adjusted |eps|
        candidates = []
        grace_rows = []  # anchors reported <90d after an execution: re-test last
        for row in g.itertuples():
            p_strict = pending_factor(ticker, row.report_date)
            # Spinoff-scale factors inside (0.5, 2) are indistinguishable
            # from earnings noise, so such rows anchor the adjusted scale.
            if 0.5 < p_strict < 2:
                if abs(row.eps_actual) > 1e-9:
                    adjusted[row.fqidx] = abs(row.eps_actual)
                    p_grace = pending_factor(ticker, row.report_date, grace_days=90)
                    if not 0.5 < p_grace < 2:
                        grace_rows.append((row, p_grace))
            else:
                candidates.append(row)
        # Two passes: newest-first (references come from newer, already
        # classified quarters), then a sweep-up for rows that had no newer
        # reference yet — e.g. the latest reported quarter of a ticker whose
        # split just executed — using older classified quarters instead.
        pending = sorted(candidates, key=lambda r: -r.fqidx)
        for offsets in ((4, 1, 2, 3), (-4, -1, -2, -3)):
            still = []
            for row in pending:
                v = abs(row.eps_actual)
                if v < 1e-9:
                    continue
                ref = adjusted.get(row.fqidx + offsets[0])  # same fiscal quarter
                if ref is None:
                    nearby = [
                        adjusted[row.fqidx + k] for k in offsets[1:] if row.fqidx + k in adjusted
                    ]
                    ref = sum(nearby) / len(nearby) if nearby else None
                if ref is None or ref < 1e-9:
                    still.append(row)  # no reference yet — retry next pass
                    continue
                p = pending_factor(ticker, row.report_date)
                if abs(math.log((v / p) / ref)) < abs(math.log(v / ref)):
                    df.loc[row.Index, "eps_actual"] = row.eps_actual / p
                    adjusted[row.fqidx] = v / p
                    n_by_ticker[ticker] = n_by_ticker.get(ticker, 0) + 1
                else:
                    adjusted[row.fqidx] = v  # already adjusted
            pending = sorted(still, key=lambda r: r.fqidx)  # oldest first for pass 2
        # Final pass: a report filed shortly AFTER an execution can still
        # carry a pre-split figure (observed on APH, whose quarter straddled
        # the execution date). Re-test those anchors against the rest of the
        # now-classified series.
        for row, p_grace in grace_rows:
            v = abs(row.eps_actual)
            others = {k: x for k, x in adjusted.items() if k != row.fqidx}
            ref = others.get(row.fqidx - 4) or others.get(row.fqidx + 4)
            if ref is None:
                nearby = [others[row.fqidx + k] for k in (-1, 1, -2, 2) if row.fqidx + k in others]
                ref = sum(nearby) / len(nearby) if nearby else None
            if ref is None or ref < 1e-9 or v < 1e-9:
                continue
            if abs(math.log((v / p_grace) / ref)) < abs(math.log(v / ref)):
                df.loc[row.Index, "eps_actual"] = row.eps_actual / p_grace
                adjusted[row.fqidx] = v / p_grace
                n_by_ticker[ticker] = n_by_ticker.get(ticker, 0) + 1
    for t, n in sorted(n_by_ticker.items()):
        print(f"rescaled {n} stale-basis quarters for {t} (known splits)", file=sys.stderr)
    return df.drop(columns=["fqidx"])


def load_events(input_dir: Path) -> pd.DataFrame:
    rows = []
    n_junk = 0
    for f in sorted(input_dir.glob("*.json")):
        for e in json.loads(f.read_text()):
            actual = e.get("eps", {}).get("actual")
            if actual is None:
                continue  # not yet reported
            estimate = e.get("eps", {}).get("estimate")
            # Junk guard: the feed occasionally repeats a quarter with the
            # numbers blown up by powers of ten (observed on PARA: -30,
            # -300, -30000 for one quarter, estimates like -16000). No real
            # S&P 500 quarterly estimate is anywhere near +/-100.
            if (estimate is not None and abs(float(estimate)) > 100) or abs(float(actual)) > 150:
                n_junk += 1
                continue
            # Same junk family, smallest scale variant: a street "actual"
            # 20x beyond the analyst estimate is a corrupted filing, not a
            # miss (adjusted actuals track estimates; impairments are
            # excluded from this basis).
            if estimate is not None and abs(float(actual)) > 20 * max(0.3, abs(float(estimate))):
                n_junk += 1
                continue
            rows.append(
                {
                    "ticker": e["symbol"],
                    "year": int(e["year"]),
                    "quarter": int(e["quarter"]),
                    "eps_actual": float(actual),
                    "report_date": e.get("report", {}).get("date"),
                    "verified": bool(e.get("report", {}).get("verified", False)),
                }
            )
    if not rows:
        raise SystemExit(f"no events found under {input_dir}")
    df = pd.DataFrame(rows)
    # Dedupe repeated events for the same fiscal quarter: prefer verified,
    # then the EARLIEST report date — junk re-filings consistently arrive
    # days after the real report.
    df["not_verified"] = ~df["verified"]
    df = (
        df.sort_values(["ticker", "year", "quarter", "not_verified", "report_date"])
        .groupby(["ticker", "year", "quarter"], as_index=False)
        .first()
        .drop(columns=["verified", "not_verified"])
    )
    print(f"dropped {n_junk} junk-scale events", file=sys.stderr)
    return df


def drop_stale_share_basis(df: pd.DataFrame) -> pd.DataFrame:
    """Drop quarters on a pre-split share basis the provider failed to adjust.

    Observed on BKNG: a 25:1 adjustment applied from fiscal 2024Q1 onward but
    not to earlier quarters, so TTM windows straddling the boundary are
    nonsense. Detection: two consecutive same-fiscal-quarter YoY ratios both
    shifted by >=10x with similar factors (a real earnings collapse or boom
    does not hit ~exactly the same >=10x factor two quarters running on this
    street-adjusted basis). Everything at or before the older quarter of the
    latest flagged pair is dropped for that ticker.
    """
    df = df.sort_values(["ticker", "year", "quarter"]).reset_index(drop=True)
    df["fqidx"] = df["year"] * 4 + (df["quarter"] - 1)
    drop_idx = []
    for _, g in df.groupby("ticker"):
        eps = dict(zip(g["fqidx"], g["eps_actual"], strict=True))
        flagged = []  # (fqidx, log-ratio)
        for idx in g["fqidx"]:
            prev = eps.get(idx - 4)
            if prev is None or abs(prev) < 0.1 or abs(eps[idx]) < 1e-9:
                continue
            r = abs(eps[idx]) / abs(prev)
            # Only shrinkage flags: the bug leaves OLD quarters unadjusted
            # (too big). A >=10x RISE is an organic boom (e.g. MU in 2026),
            # since a forward split makes later quarters smaller, not bigger.
            if r <= 0.1:
                flagged.append((idx, r))
        cutoff = None
        for (i1, r1), (i2, r2) in zip(flagged, flagged[1:], strict=False):
            if i2 - i1 == 1 and 0.7 < (r1 / r2) < 1.3:
                cutoff = max(cutoff or -1, i2 - 4)
        if cutoff is not None:
            drop_idx += list(g.index[g["fqidx"] <= cutoff])
    if drop_idx:
        dropped = df.loc[drop_idx]
        for t, g in dropped.groupby("ticker"):
            print(
                f"dropped {len(g)} stale-share-basis quarters for {t} "
                f"(through {g.year.max()}Q{g.loc[g.year.idxmax(), 'quarter']})",
                file=sys.stderr,
            )
        df = df.drop(index=drop_idx)
    return df.drop(columns=["fqidx"]).reset_index(drop=True)


def add_ttm_growth(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ticker", "year", "quarter"]).reset_index(drop=True)
    df["fqidx"] = df["year"] * 4 + (df["quarter"] - 1)

    def per_ticker(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        by_idx = dict(zip(g["fqidx"], g["eps_actual"], strict=True))
        ttm = []
        for idx in g["fqidx"]:
            window = [by_idx.get(idx - k) for k in range(4)]
            ttm.append(sum(window) if all(v is not None for v in window) else None)
        g["eps_ttm"] = ttm
        ttm_by_idx = dict(zip(g["fqidx"], g["eps_ttm"], strict=True))
        growth = []
        for idx, cur in zip(g["fqidx"], g["eps_ttm"], strict=True):
            nxt = ttm_by_idx.get(idx + 1)
            if cur is None or nxt is None or cur == 0:
                growth.append(None)
            else:
                growth.append((nxt - cur) / abs(cur) * 100.0)
        g["eps_ttm_growth_next_q"] = growth
        return g

    out = df.groupby("ticker", group_keys=False)[df.columns].apply(per_ticker)
    return out.drop(columns=["fqidx"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--splits", type=Path, default=SPLITS)
    args = ap.parse_args()

    events = load_events(args.input_dir)
    events = rescale_known_splits(events, args.splits)
    events = drop_stale_share_basis(events)
    out = add_ttm_growth(events)
    out["source"] = "robinhood"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)
    n_growth = out["eps_ttm_growth_next_q"].notna().sum()
    print(
        f"wrote {args.out}: {len(out)} ticker-quarters, {out.ticker.nunique()} tickers, "
        f"{out.year.min()}Q{out.quarter.min()}-{out.year.max()}Q{out.quarter.max()}, "
        f"{n_growth} with next-q TTM growth"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
