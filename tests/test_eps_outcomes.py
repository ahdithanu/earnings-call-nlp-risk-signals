"""Tests for the split-rescaling logic in build_eps_outcomes."""

import json

import pandas as pd

from scripts.build_eps_outcomes import add_ttm_growth, rescale_known_splits


def make_df(ticker, rows):
    return pd.DataFrame(
        [
            {
                "ticker": ticker,
                "year": y,
                "quarter": q,
                "eps_actual": eps,
                "report_date": d,
            }
            for y, q, eps, d in rows
        ]
    )


def write_splits(tmp_path, splits):
    p = tmp_path / "splits.json"
    p.write_text(json.dumps({"as_of": "2026-12-30", "source": "test", "splits": splits}))
    return p


def test_interleaved_stale_rows_rescaled_individually(tmp_path):
    # 4:1 split in late 2024; the feed adjusted some pre-split rows (0.50,
    # 0.53) but left others on the old basis (2.08, 2.40) — like ANET.
    splits = write_splits(
        tmp_path, [{"ticker": "T", "execution_date": "2024-12-04", "split_from": 1, "split_to": 4}]
    )
    df = make_df(
        "T",
        [
            (2023, 4, 2.08, "2024-02-12"),  # stale (4x)
            (2024, 1, 0.50, "2024-05-07"),  # already adjusted
            (2024, 2, 0.53, "2024-07-30"),  # already adjusted
            (2024, 3, 2.40, "2024-11-07"),  # stale (4x)
            (2024, 4, 0.65, "2025-02-18"),  # post-split anchor
            (2025, 1, 0.60, "2025-05-06"),
            (2025, 2, 0.62, "2025-07-29"),
            (2025, 3, 0.70, "2025-11-04"),
        ],
    )
    out = rescale_known_splits(df, splits).set_index(["year", "quarter"]).eps_actual
    assert out[(2023, 4)] == 0.52
    assert out[(2024, 1)] == 0.50  # untouched
    assert out[(2024, 2)] == 0.53  # untouched
    assert out[(2024, 3)] == 0.60
    assert out[(2024, 4)] == 0.65


def test_organic_boom_without_split_untouched(tmp_path):
    # A real >=10x earnings boom (like MU's) with no split on record.
    splits = write_splits(tmp_path, [])
    rows = [
        (2024 + (q - 1) // 4, (q - 1) % 4 + 1, eps, f"2024-0{min(q, 9)}-01")
        for q, eps in enumerate([0.05, 0.10, 0.50, 1.50, 2.50, 3.00], start=1)
    ]
    df = make_df("MU", rows)
    out = rescale_known_splits(df, splits)
    assert (out.eps_actual == df.eps_actual).all()


def test_report_just_after_execution_rescaled_via_grace(tmp_path):
    # Reported seven weeks AFTER the 2:1 execution but still on the old
    # basis — like APH fiscal 2026Q3.
    splits = write_splits(
        tmp_path, [{"ticker": "T", "execution_date": "2026-09-03", "split_from": 1, "split_to": 2}]
    )
    df = make_df(
        "T",
        [
            (2025, 3, 0.24, "2025-10-22"),  # pre-split report, feed adjusted
            (2025, 4, 0.25, "2026-01-28"),
            (2026, 1, 0.27, "2026-04-29"),
            (2026, 2, 0.34, "2026-07-29"),
            (2026, 3, 0.80, "2026-10-28"),  # post-execution report, stale basis
        ],
    )
    out = rescale_known_splits(df, splits).set_index(["year", "quarter"]).eps_actual
    assert out[(2026, 3)] == 0.40
    assert out[(2026, 2)] == 0.34


def test_spinoff_scale_factors_ignored(tmp_path):
    # 1000:1281-style adjustment factors sit inside ordinary earnings noise
    # and must never trigger a rescale.
    splits = write_splits(
        tmp_path,
        [{"ticker": "T", "execution_date": "2024-04-02", "split_from": 1000, "split_to": 1281}],
    )
    df = make_df(
        "T",
        [(2023, 4, 0.80, "2024-02-01"), (2024, 4, 0.62, "2025-02-01")],
    )
    out = rescale_known_splits(df, splits)
    assert (out.eps_actual == df.eps_actual).all()


def test_missing_snapshot_is_a_noop(tmp_path):
    df = make_df("T", [(2024, 1, 1.0, "2024-04-01")])
    out = rescale_known_splits(df, tmp_path / "absent.json")
    assert (out.eps_actual == df.eps_actual).all()


def test_ttm_growth_matches_panel_formula():
    rows = [(2024, q, float(q), f"2024-0{q * 2}-01") for q in (1, 2, 3, 4)]
    rows += [(2025, 1, 5.0, "2025-02-01")]
    g = add_ttm_growth(make_df("T", rows)).set_index(["year", "quarter"])
    # ttm(2024Q4)=1+2+3+4=10, ttm(2025Q1)=2+3+4+5=14 -> growth 40%
    assert g.loc[(2024, 4), "eps_ttm"] == 10.0
    assert round(g.loc[(2024, 4), "eps_ttm_growth_next_q"], 6) == 40.0
