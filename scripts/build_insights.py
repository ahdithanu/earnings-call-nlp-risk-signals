"""Build insight readouts for every company's LATEST available call.

One pass over the transcript sources + the committed feature parquet:

  parquet(s) -> per-ticker history series: the validated panel, extended by
              the calibrated recent layer (recent_uncertainty_signals.parquet
              — the same series the watchlist scores), so the readout
              describes the genuinely latest call, not the panel's frozen edge
  corpora   -> evidence for that latest call: which lexicon terms drove the
              score (vs the company's prior-call term mix) and the
              highest-density executive sentences, with matched terms. The
              transcript comes from whichever source carries the latest call:
              the panel dataset, the Rogersurf live dataset, or the Alpha
              Vantage transcript cache.
  compose   -> earnings_signals/insights.py turns both into plain-English
              readouts (claim / driver / character / terms / receipts)

Honesty rules for live-source (non-panel) latest calls:
  - the hedging level is benchmarked on the CALIBRATED density (the same
    affine the signals layer applies), against panel+recent history;
  - CEO/CFO channel densities are calibrated with the same per-source
    affine (same lexicon, same transcription-style effect) and compared to
    the ticker's panel role history — skipped when roles can't be
    attributed or no calibration metadata exists;
  - directional-tone context is NOT computed (tone lexicons have no
    cross-source calibration), and the readout says so instead of implying
    tone was measured;
  - each readout carries ``source`` so consumers can show provenance.

Writes data/processed/latest_insights.json — the artifact behind
GET /insight/{ticker}, the explorer's readout cards, and the weekly brief.
Only brief excerpt sentences are stored, never transcripts.
"""

import json
import os
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pandas as pd
from datasets import load_dataset

from earnings_signals.av_signals import fiscal_offsets, fiscal_to_calendar, qa_text_from_av
from earnings_signals.exec_roles import exec_qa_by_role, role_of_title
from earnings_signals.insights import Excerpt, SeriesContext, compose_readout, series_context
from earnings_signals.lexicon import load_uncertainty_terms
from earnings_signals.qa_extract import extract_qa
from earnings_signals.qa_isolation import isolate_executive_qa
from earnings_signals.uncertainty import NEGATION_WINDOW, NEGATORS, count_uncertainty, tokenize
from earnings_signals.universe import select_universe

DATASET = "glopardo/sp500-earnings-transcripts"
RECENT_DATASET = "Rogersurf/earnings-call-transcripts"
PARQUET = "data/processed/sp500_uncertainty_features.parquet"
RECENT = "data/processed/recent_uncertainty_signals.parquet"
CALIBRATION = "data/processed/recent_calibration.json"
AV_CACHE = "data/av_transcripts/av_transcripts.jsonl.gz"
OUT_PATH = "data/processed/latest_insights.json"

TOP_TERMS = 5
BASELINE_TERMS = 10
MAX_EXCERPTS = 3
MIN_EXCERPT_TOKENS = 8
MAX_EXCERPT_TOKENS = 70
MIN_EXCERPT_MATCHES = 2
MIN_QA_TOKENS = 500

_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")


def term_counts(text: str, lexicon: set[str]) -> Counter:
    """Negation-aware term counts (same rule as the density scorer)."""
    tokens = tokenize(text)
    counts: Counter = Counter()
    for i, tok in enumerate(tokens):
        if tok in lexicon and not any(
            w in NEGATORS for w in tokens[max(0, i - NEGATION_WINDOW) : i]
        ):
            counts[tok] += 1
    return counts


def best_sentences(text: str, role: str, lexicon: set[str]) -> list[Excerpt]:
    """Highest-uncertainty sentences of one speaker scope, with matches."""
    out = []
    for m in _SENTENCE_RE.finditer(text):
        sentence = m.group(0).strip()
        tokens = tokenize(sentence)
        if not (MIN_EXCERPT_TOKENS <= len(tokens) <= MAX_EXCERPT_TOKENS):
            continue
        matched = [t for t in dict.fromkeys(tokens) if t in lexicon]
        n_matches = sum(1 for t in tokens if t in lexicon)
        if n_matches >= MIN_EXCERPT_MATCHES:
            out.append((n_matches / len(tokens), Excerpt(role, sentence, matched)))
    out.sort(key=lambda pair: pair[0], reverse=True)
    return [e for _, e in out]


def history_series(g: pd.DataFrame, col: str, drop_last: bool) -> list[tuple[str, float]]:
    rows = g.iloc[:-1] if drop_last else g
    return [
        (str(r.datacqtr), float(getattr(r, col)))
        for r in rows.itertuples()
        if pd.notna(getattr(r, col))
    ]


def panel_latest_context(g: pd.DataFrame, col: str) -> SeriesContext | None:
    latest_val = g.iloc[-1][col]
    if pd.isna(latest_val):
        return None
    return series_context(history_series(g, col, drop_last=True), float(latest_val))


def av_role_buckets(turns: list[dict]) -> dict[str, str]:
    """Q&A speech per role from pre-titled turns (Alpha Vantage format)."""
    qa_from = next(
        (i for i, t in enumerate(turns) if "analyst" in str(t.get("title", "")).lower()), None
    )
    if qa_from is None:
        return {}
    buckets: dict[str, list[str]] = {}
    for t in turns[qa_from:]:
        title = str(t.get("title", ""))
        low = title.lower()
        if "analyst" in low or "operator" in low or str(t.get("speaker", "")).lower() == "operator":
            continue
        role = role_of_title(title)
        if t.get("content"):
            buckets.setdefault(role, []).append(str(t["content"]))
    return {role: " ".join(parts) for role, parts in buckets.items()}


def calibrated_role_context(
    panel_g: pd.DataFrame, col: str, role_text: str | None, lexicon: set, cal: dict | None
) -> SeriesContext | None:
    """Context of a live-source role density vs the ticker's PANEL role
    history, after the per-source affine. None when roles weren't
    attributed or no calibration metadata is available."""
    if not role_text or cal is None:
        return None
    raw = count_uncertainty(role_text, lexicon).density
    if raw is None:
        return None
    hist = history_series(panel_g, col, drop_last=False)
    if len(hist) < 2:
        return None
    return series_context(hist, cal["a"] + cal["b"] * raw)


def load_live_lookups(panel: pd.DataFrame, recent: pd.DataFrame):
    """Transcript lookups keyed by (ticker, year, quarter) for whichever
    live sources the recent layer's latest calls actually need."""
    sources = set(recent["source"].unique()) if len(recent) else set()
    rs_lookup: dict[tuple[str, int, int], str] = {}
    av_lookup: dict[tuple[str, int, int], list[dict]] = {}

    if "rogersurf" in sources:
        raw = load_dataset(RECENT_DATASET)["train"].to_pandas()
        raw = raw[raw["ticker"].isin(set(panel["ticker"]))].copy()
        raw["cd"] = pd.to_datetime(raw["call_date"], errors="coerce", utc=True)
        raw = raw.dropna(subset=["cd", "transcript"])
        raw["year"] = raw["cd"].dt.year
        raw["quarter"] = raw["cd"].dt.quarter
        raw["_tlen"] = raw["transcript"].str.len()
        raw = raw.sort_values("_tlen", ascending=False).drop_duplicates(
            ["ticker", "year", "quarter"]
        )
        rs_lookup = {
            (str(r.ticker), int(r.year), int(r.quarter)): r.transcript for r in raw.itertuples()
        }

    if "alphavantage" in sources and Path(AV_CACHE).exists():
        from scripts.fetch_av_transcripts import load_cache

        offsets = fiscal_offsets(panel)
        for (symbol, flabel), rec in load_cache(Path(AV_CACHE)).items():
            if rec["status"] != "ok" or symbol not in offsets:
                continue
            year, quarter = fiscal_to_calendar(flabel, offsets[symbol])
            av_lookup[(symbol, year, quarter)] = rec["turns"]

    return rs_lookup, av_lookup


def main() -> None:
    lexicon = load_uncertainty_terms()
    panel = pd.read_parquet(PARQUET).sort_values(["ticker", "year", "quarter"])
    recent = (
        pd.read_parquet(RECENT).sort_values(["ticker", "year", "quarter"])
        if Path(RECENT).exists()
        else pd.DataFrame(columns=["ticker", "source"])
    )
    recent_by_ticker = dict(tuple(recent.groupby("ticker"))) if len(recent) else {}
    calibration = (
        json.loads(Path(CALIBRATION).read_text(encoding="utf-8"))
        if Path(CALIBRATION).exists()
        else {}
    )

    raw = load_dataset(DATASET)["train"].to_pandas()
    raw = raw[select_universe(raw) & raw["year"].notna()].copy()
    raw["year"] = raw["year"].astype(int)
    raw["quarter"] = raw["quarter"].astype(int)
    raw["_tlen"] = raw["transcript"].str.len()
    raw = raw.sort_values("_tlen", ascending=False).drop_duplicates(["ticker", "year", "quarter"])
    raw = raw.sort_values(["ticker", "year", "quarter"])

    rs_lookup, av_lookup = load_live_lookups(panel, recent)

    insights: dict[str, dict] = {}
    skipped = 0
    n_live = 0
    for ticker, g in panel.groupby("ticker"):
        panel_latest = g.iloc[-1]
        if pd.isna(panel_latest["uncertainty_density_qa"]) or len(g) < 3:
            skipped += 1
            continue
        calls = raw[raw["ticker"] == ticker]

        # ---- the genuinely latest call: panel, or the recent layer's last --
        rec_g = recent_by_ticker.get(ticker)
        live = None  # (row, qa_text, by_role, source)
        if rec_g is not None and len(rec_g):
            row = rec_g.iloc[-1]
            source = str(row["source"])
            key = (str(ticker), int(row["year"]), int(row["quarter"]))
            if source == "rogersurf" and key in rs_lookup:
                transcript = rs_lookup[key]
                qa = extract_qa(transcript) or ""
                by_role, _ = exec_qa_by_role(transcript)
                if not by_role:
                    iso = isolate_executive_qa(transcript)
                    by_role = {"exec": iso.text} if iso.mode == "exec_turns" else {}
                live = (row, qa, by_role, source)
            elif source == "alphavantage" and key in av_lookup:
                turns = av_lookup[key]
                qa = qa_text_from_av(turns) or ""
                live = (row, qa, av_role_buckets(turns), source)
            # a recent row whose transcript can't be re-fetched falls back to
            # the panel-latest readout rather than dropping the ticker

        if live is not None and len(tokenize(live[1])) >= MIN_QA_TOKENS:
            row, qa, by_role, source = live
            n_live += 1
            # history = full panel series + recent rows BEFORE the latest
            qa_hist = history_series(g, "uncertainty_density_qa", drop_last=False)
            qa_hist += [
                (str(r.datacqtr), float(r.uncertainty_density_qa))
                for r in rec_g.iloc[:-1].itertuples()
            ]
            cal = calibration.get(source)
            baseline_calls = calls["transcript"]  # every panel call is prior here
            quarter_label = str(row["datacqtr"])
            qa_value = float(row["uncertainty_density_qa"])
            ceo_ctx = calibrated_role_context(
                g, "uncertainty_density_ceo", by_role.get("ceo"), lexicon, cal
            )
            cfo_ctx = calibrated_role_context(
                g, "uncertainty_density_cfo", by_role.get("cfo"), lexicon, cal
            )
            neg_ctx = pos_ctx = None  # tone has no cross-source calibration
        else:
            source = "panel"
            latest = panel_latest
            latest_call = calls[
                (calls["year"] == latest["year"]) & (calls["quarter"] == latest["quarter"])
            ]
            if latest_call.empty:
                skipped += 1
                continue
            transcript = latest_call.iloc[0]["transcript"]
            qa = extract_qa(transcript) or ""
            by_role, _ = exec_qa_by_role(transcript)
            if not by_role:
                iso = isolate_executive_qa(transcript)
                by_role = {"exec": iso.text} if iso.mode == "exec_turns" else {}
            qa_hist = history_series(g, "uncertainty_density_qa", drop_last=True)
            baseline_calls = calls[
                ~((calls["year"] == latest["year"]) & (calls["quarter"] == latest["quarter"]))
            ]["transcript"]
            quarter_label = str(latest["datacqtr"])
            qa_value = float(latest["uncertainty_density_qa"])
            ceo_ctx = panel_latest_context(g, "uncertainty_density_ceo")
            cfo_ctx = panel_latest_context(g, "uncertainty_density_cfo")
            neg_ctx = panel_latest_context(g, "negative_density_qa")
            pos_ctx = panel_latest_context(g, "positive_density_qa")

        # ---- evidence: term attribution ------------------------------------
        latest_terms = term_counts(qa, lexicon)
        baseline: Counter = Counter()
        for t in baseline_calls:
            baseline.update(term_counts(extract_qa(t) or "", lexicon))
        top_terms = latest_terms.most_common(TOP_TERMS)
        baseline_terms = [t for t, _ in baseline.most_common(BASELINE_TERMS)]

        # ---- evidence: excerpts (prefer role-attributed speech) --------------
        excerpts: list[Excerpt] = []
        for role in ("ceo", "cfo"):
            if by_role.get(role):
                excerpts.extend(best_sentences(by_role[role], role, lexicon)[:2])
        if not excerpts:
            fallback_text = by_role.get("exec") or qa
            excerpts = best_sentences(fallback_text, "exec", lexicon)
        excerpts = excerpts[:MAX_EXCERPTS]

        readout = compose_readout(
            ticker=str(ticker),
            company=str(panel_latest["company"]),
            quarter=quarter_label,
            qa_history=qa_hist,
            qa_value=qa_value,
            ceo=ceo_ctx,
            cfo=cfo_ctx,
            negative=neg_ctx,
            positive=pos_ctx,
            top_terms=[(t, int(c)) for t, c in top_terms],
            baseline_terms=baseline_terms,
            excerpts=excerpts,
            source=source,
        )
        insights[str(ticker)] = readout.to_dict()

    payload = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%d"),
        "source": "latest available call per ticker (panel + calibrated recent layer)",
        "count": len(insights),
        "insights": insights,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    size_kb = os.path.getsize(OUT_PATH) // 1024
    by_source = Counter(r["source"] for r in insights.values())
    print(
        f"wrote {OUT_PATH}: {len(insights)} readouts ({skipped} skipped, "
        f"{n_live} live-source: {dict(by_source)}), {size_kb} KB"
    )


if __name__ == "__main__":
    main()
