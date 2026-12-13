from datetime import UTC, datetime

import pandas as pd
import pytest

from earnings_signals.av_signals import (
    MIN_CALIBRATION_OVERLAP,
    calibrate,
    fiscal_offsets,
    fiscal_to_calendar,
    qa_text_from_av,
    qidx,
    qlabel,
)
from scripts.fetch_av_transcripts import calibration_pairs, select_targets


def test_qidx_roundtrip():
    for label in ["2013Q1", "2024Q4", "2026Q3"]:
        assert qlabel(qidx(label)) == label


def test_fiscal_offsets_and_mapping():
    panel = pd.DataFrame(
        {
            # calendar-aligned: reports fiscal Q in the following calendar Q
            "ticker": ["XYZ", "XYZ", "AAPL", "AAPL", "MSFT"],
            "datacqtr": ["2024Q2", "2024Q3", "2024Q4", "2025Q1", "2024Q4"],
            "datafqtr": ["2024Q1", "2024Q2", "2024Q4", "2025Q1", "2025Q1"],
        }
    )
    off = fiscal_offsets(panel)
    assert off == {"XYZ": 1, "AAPL": 0, "MSFT": -1}
    # XYZ fiscal 2026Q3 is reported on the calendar 2026Q4 call
    assert fiscal_to_calendar("2026Q3", off["XYZ"]) == (2026, 4)
    # AAPL's offset-fiscal year: fiscal 2026Q4 call happens calendar 2026Q4
    assert fiscal_to_calendar("2026Q4", off["AAPL"]) == (2026, 4)
    # MSFT: fiscal 2026Q2 call happens calendar 2026Q1
    assert fiscal_to_calendar("2026Q2", off["MSFT"]) == (2026, 1)
    # year rollover both directions
    assert fiscal_to_calendar("2026Q4", 1) == (2027, 1)
    assert fiscal_to_calendar("2026Q1", -1) == (2025, 4)


TURNS = [
    {"speaker": "Operator", "title": "Operator", "content": "Welcome everyone."},
    {"speaker": "Jane Doe", "title": "Chief Executive Officer", "content": "Prepared remarks."},
    {"speaker": "Amy Wu", "title": "Analyst", "content": "What risks do you see?"},
    {"speaker": "Jane Doe", "title": "Chief Executive Officer", "content": "Risks may vary."},
    {"speaker": "Operator", "title": "Operator", "content": "Next question."},
]


def test_qa_text_is_full_qa_from_first_analyst_turn():
    qa = qa_text_from_av(TURNS)
    # analyst question, exec answer AND operator interjection all included
    # (extract_qa's suffix contract); prepared remarks excluded
    assert qa == "What risks do you see? Risks may vary. Next question."
    assert qa_text_from_av(TURNS[:2]) is None  # no analyst turn -> no Q&A


def test_calibration_gate_thin_overlap_and_poor_fit():
    few = pd.Series([1.0, 2.0, 3.0])
    cal = calibrate(few, few)
    assert not cal.ok and "overlap pairs" in cal.reason

    n = MIN_CALIBRATION_OVERLAP
    av = pd.Series([float(i % 7) for i in range(n)])
    noise = pd.Series([float((i * 13) % 5) for i in range(n)])
    cal = calibrate(av, noise)
    assert not cal.ok and "corr" in cal.reason


def test_calibration_recovers_affine_map():
    n = MIN_CALIBRATION_OVERLAP + 5
    av = pd.Series([0.5 + 0.1 * i for i in range(n)])
    panel = 0.3 + 1.2 * av
    cal = calibrate(av, panel)
    assert cal.ok and cal.n_overlap == n
    assert cal.corr == pytest.approx(1.0)
    assert cal.a == pytest.approx(0.3, abs=1e-9)
    assert cal.b == pytest.approx(1.2, abs=1e-9)


def test_calibration_pairs_deterministic_panel_era():
    panel = pd.DataFrame(
        {
            "ticker": ["AAA"] * 3 + ["BBB"] * 2 + ["CCC"] * 3,
            "year": [2023, 2024, 2024, 2024, 2024, 2023, 2024, 2024],
            "quarter": [4, 1, 2, 1, 2, 4, 1, 2],
            "qa_isolated": [True] * 7 + [False],
            "datafqtr": [
                "2023Q3",
                "2023Q4",
                "2024Q1",
                "2023Q4",
                "2024Q1",
                "2023Q3",
                "2023Q4",
                "2024Q1",
            ],
        }
    )
    pairs = calibration_pairs(panel, n=2)
    # AAA and CCC tie on usable depth? AAA has 3 usable, CCC 2 usable, BBB 2;
    # ranking: AAA first, then BBB (alphabetical tie-break over CCC)
    assert pairs[0] == ("AAA", "2024Q1")
    assert pairs[1] == ("BBB", "2024Q1")


def test_select_targets_prioritizes_calibration():
    now = datetime(2026, 12, 13, tzinfo=UTC)
    cache = {("AAA", "2020Q4"): {"status": "ok", "fetched": "2026-12-01"}}
    targets = select_targets(
        ["AAA", "BBB"],
        ["2026Q4"],
        cache,
        now,
        calibration=[("AAA", "2020Q4"), ("BBB", "2021Q1")],
    )
    # fetched calibration pair skipped; unfetched one comes before fresh pairs
    assert targets[0] == ("BBB", "2021Q1")
    assert ("AAA", "2020Q4") not in targets
    assert set(targets[1:]) == {("AAA", "2026Q4"), ("BBB", "2026Q4")}
