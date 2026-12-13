"""Alpha Vantage transcripts -> the calibrated recent-signals layer.

Pure, unit-tested pieces behind scripts/fetch_recent_signals.py's Alpha
Vantage extension (no IO here). Three problems this module solves:

FISCAL -> CALENDAR. The EARNINGS_CALL_TRANSCRIPT endpoint labels a call by
the FISCAL quarter it reports (the panel's ``datafqtr``), while the signals
layer keys everything by the CALENDAR quarter the call happened in
(``datacqtr``). The mapping is a per-ticker constant offset, and the panel
already knows it: for every ticker, offset = qidx(datacqtr) -
qidx(datafqtr), taken as the mode over its panel rows (+1 for the ~390
calendar-aligned tickers that report a quarter after it closes; 0/-1/-2/-3
for offset fiscal years such as AAPL and MSFT).

Q&A TEXT. The signals layer scores the FULL Q&A section (analyst questions
included — same contract as qa_extract.extract_qa, which returns the
transcript suffix from the boundary). For Alpha Vantage's pre-segmented
turns that is every turn from the first analyst-titled turn onward.

CALIBRATION. Different transcription pipelines put the same call on
slightly different density scales (the Rogersurf source runs ~0.075 lower
than the panel source), and the watchlist z-scores a ticker's latest call
against its own PANEL history, so an uncalibrated level shift would bias
every z. Calibration is estimated exactly as for Rogersurf: on calls that
exist in BOTH sources (the fetcher deliberately pulls a fixed set of
panel-era fiscal quarters for this), fit panel_density ~ a + b *
av_density and apply. Until enough overlap pairs exist — or if the fit is
poor — the gate refuses, and the Alpha Vantage layer is skipped loudly
rather than shipped uncalibrated.
"""

from dataclasses import dataclass

import pandas as pd

MIN_CALIBRATION_OVERLAP = 15
MIN_CALIBRATION_CORR = 0.80

_ANALYST = "analyst"


def qidx(label: str) -> int:
    """'2026Q3' -> comparable quarter index."""
    return int(label[:4]) * 4 + int(label[-1])


def qlabel(idx: int) -> str:
    return f"{(idx - 1) // 4}Q{(idx - 1) % 4 + 1}"


def fiscal_offsets(panel: pd.DataFrame) -> dict[str, int]:
    """Per-ticker qidx(datacqtr) - qidx(datafqtr), the mode over panel rows."""
    p = panel[["ticker", "datacqtr", "datafqtr"]].dropna()
    off = p["datacqtr"].map(qidx) - p["datafqtr"].map(qidx)
    return {t: int(s.mode().iat[0]) for t, s in off.groupby(p["ticker"])}


def fiscal_to_calendar(fiscal_label: str, offset: int) -> tuple[int, int]:
    """(calendar year, calendar quarter) of the call reporting fiscal_label."""
    i = qidx(fiscal_label) + offset
    return (i - 1) // 4, (i - 1) % 4 + 1


def qa_text_from_av(turns: list[dict]) -> str | None:
    """Full Q&A text: every turn from the first analyst-titled turn onward
    (operator and analysts included — the extract_qa contract), or None
    when no analyst turn exists (no identifiable Q&A)."""
    qa_from = next(
        (i for i, t in enumerate(turns) if _ANALYST in str(t.get("title", "")).lower()),
        None,
    )
    if qa_from is None:
        return None
    return " ".join(str(t.get("content", "")) for t in turns[qa_from:] if t.get("content"))


@dataclass
class Calibration:
    ok: bool
    n_overlap: int
    corr: float | None
    a: float | None  # panel_density ≈ a + b * av_density
    b: float | None
    reason: str = ""


def calibrate(av_density: pd.Series, panel_density: pd.Series) -> Calibration:
    """Affine fit on same-call density pairs, refused when the evidence is
    thin or the sources don't track each other."""
    n = len(av_density)
    if n < MIN_CALIBRATION_OVERLAP:
        return Calibration(
            False,
            n,
            None,
            None,
            None,
            reason=f"only {n} overlap pairs (< {MIN_CALIBRATION_OVERLAP}); the Alpha "
            "Vantage layer stays off until the calibration set accumulates",
        )
    corr = float(av_density.corr(panel_density))
    if not corr >= MIN_CALIBRATION_CORR:  # also catches NaN
        return Calibration(
            False,
            n,
            corr,
            None,
            None,
            reason=f"overlap corr {corr:.3f} < {MIN_CALIBRATION_CORR}; refusing to "
            "calibrate on sources that don't track each other",
        )
    cov = float(((av_density - av_density.mean()) * (panel_density - panel_density.mean())).mean())
    var = float(((av_density - av_density.mean()) ** 2).mean())
    b = cov / var
    a = float(panel_density.mean()) - b * float(av_density.mean())
    return Calibration(True, n, corr, a, b)
