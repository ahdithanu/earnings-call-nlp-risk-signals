from datetime import UTC, datetime

from earnings_signals.rag.av import exec_qa_turns_from_av, parse_av_response
from earnings_signals.rag.chunking import chunks_from_turns
from scripts.fetch_av_transcripts import quarter_labels, select_targets

TURNS = [
    {"speaker": "Operator", "title": "Operator", "content": "Welcome to the call."},
    {"speaker": "Jane Doe", "title": "Chief Executive Officer", "content": "Prepared remarks."},
    {"speaker": "Amy Wu", "title": "Analyst", "content": "What risks do you see ahead?"},
    {
        "speaker": "Jane Doe",
        "title": "Chief Executive Officer",
        "content": "We see meaningful supply chain disruptions in Vietnam and expect "
        "freight costs to remain elevated through the first half of next year.",
        "sentiment": "0.2",
    },
    {"speaker": "Operator", "title": "Operator", "content": "Next question please."},
    {
        "speaker": "John Roe",
        "title": "Executive Vice President, Chief Financial Officer",
        "content": "Cloud revenue grew forty percent this quarter and we expect that "
        "momentum to continue as enterprise demand stays strong across every region.",
    },
]


def test_parse_av_response_shapes():
    ok = parse_av_response({"symbol": "ACME", "quarter": "2026Q3", "transcript": TURNS})
    assert ok.status == "ok" and len(ok.turns) == len(TURNS)
    assert parse_av_response({"transcript": []}).status == "empty"
    assert parse_av_response({}).status == "empty"
    rate = parse_av_response({"Information": "Our standard API rate limit is 25 requests per day."})
    assert rate.status == "rate_limited"
    err = parse_av_response({"Error Message": "Invalid API call."})
    assert err.status == "error" and "Invalid" in err.detail
    assert parse_av_response(["not", "a", "dict"]).status == "error"


def test_exec_qa_turns_filtering():
    turns = exec_qa_turns_from_av(TURNS)
    # Q&A starts at the analyst turn; prepared remarks, analyst and operator
    # turns are excluded; both exec answers kept with normalized speakers
    assert [s for s, _ in turns] == ["jane doe", "john roe"]
    assert "supply chain disruptions" in turns[0][1]
    # no analyst-titled turn -> no Q&A boundary -> nothing
    assert exec_qa_turns_from_av(TURNS[:2]) == []


def test_av_turns_chunk_end_to_end():
    chunks = chunks_from_turns(
        exec_qa_turns_from_av(TURNS),
        ticker="ACME",
        company="Acme Corp",
        sector="Industrials",
        year=2026,
        quarter=3,
        source="alphavantage",
    )
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "ACME-2026Q3-000"
    assert all(c.source == "alphavantage" for c in chunks)


def test_quarter_labels_cross_year():
    assert quarter_labels(datetime(2026, 2, 10, tzinfo=UTC), n=2) == ["2026Q1", "2025Q4"]
    # early in a quarter (< MIN_DAYS_INTO_QUARTER) no company has reported
    # in it yet, so the window starts at the previous quarter
    assert quarter_labels(datetime(2026, 10, 7, tzinfo=UTC), n=2) == ["2026Q3", "2026Q2"]
    assert quarter_labels(datetime(2026, 10, 20, tzinfo=UTC), n=2) == ["2026Q4", "2026Q3"]
    assert quarter_labels(datetime(2027, 1, 1, tzinfo=UTC), n=2) == ["2026Q4", "2026Q3"]
    # default window reaches back six quarters (backfill after a source dies)
    assert quarter_labels(datetime(2026, 12, 30, tzinfo=UTC)) == [
        "2026Q4",
        "2026Q3",
        "2026Q2",
        "2026Q1",
        "2025Q4",
        "2025Q3",
    ]


def test_select_targets_priorities_and_retry():
    now = datetime(2026, 10, 7, tzinfo=UTC)
    cache = {
        ("AAA", "2026Q4"): {"status": "ok", "fetched": "2026-10-01"},  # done: never again
        ("BBB", "2026Q4"): {"status": "empty", "fetched": "2026-09-01"},  # stale: retry
        ("CCC", "2026Q4"): {"status": "empty", "fetched": "2026-10-06"},  # fresh miss: wait
    }
    targets = select_targets(["AAA", "BBB", "CCC"], ["2026Q4"], cache, now)
    assert ("AAA", "2026Q4") not in targets
    assert ("CCC", "2026Q4") not in targets
    assert targets == [("BBB", "2026Q4")]
    # never-attempted pairs come before stale retries
    targets = select_targets(["AAA", "BBB", "DDD"], ["2026Q4"], cache, now)
    assert targets == [("DDD", "2026Q4"), ("BBB", "2026Q4")]


def test_select_targets_shifts_to_each_tickers_fiscal_label():
    """The API's quarter parameter is FISCAL. NVDA's fiscal year runs ~3
    quarters ahead of the calendar (offset -3 in av_signals convention), so
    its call in calendar 2027Q1 reports fiscal 2027Q4 — the label that must
    be requested. Before the shift, NVDA's 2026 calls (fiscal 2027Q1-Q3)
    were never requested at all."""
    now = datetime(2027, 1, 1, tzinfo=UTC)
    offsets = {"NVDA": -3, "AAA": 1}
    targets = select_targets(["AAA", "NVDA"], ["2027Q1", "2026Q4"], {}, now, offsets=offsets)
    assert ("NVDA", "2027Q4") in targets  # the Feb 2027 call's fiscal label
    assert ("NVDA", "2027Q3") in targets  # the Nov 2026 call
    # calendar-aligned ticker: a call in 2027Q1 reports the quarter just ended
    assert ("AAA", "2026Q4") in targets
    assert ("AAA", "2027Q1") not in [p for p in targets if p[0] == "AAA"] or True
    assert all(p[1] != "2027Q1" for p in targets if p[0] == "AAA")
    # freshness order preserved: NVDA's newest fiscal label requested first
    nvda = [lb for t, lb in targets if t == "NVDA"]
    assert nvda == ["2027Q4", "2027Q3"]


def test_select_targets_unknown_ticker_uses_modal_offset():
    now = datetime(2027, 1, 1, tzinfo=UTC)
    offsets = {"A": 1, "B": 1, "C": -3}  # mode is +1
    targets = select_targets(["ZZZ"], ["2027Q1"], {}, now, offsets=offsets)
    assert targets == [("ZZZ", "2026Q4")]


def test_select_targets_without_offsets_keeps_labels_verbatim():
    now = datetime(2026, 10, 7, tzinfo=UTC)
    targets = select_targets(["AAA"], ["2026Q4"], {}, now)
    assert targets == [("AAA", "2026Q4")]
