"""Offline tests for the LLM-as-judge harness (evals/eval_ask_judge.py).

No network, no API key: these cover the judge-reply parsing, verdict
logic, and aggregation — the parts that must be correct before the
harness is ever run in a keyed environment.
"""

import json

import pytest

from evals.eval_ask_judge import Verdict, judge_verdict, parse_judge_reply, summarize


def _reply(sentences):
    return json.dumps({"sentences": sentences})


GOOD = [
    {"text": "Executives cited tariff costs. [1]", "supported": True, "why": "verbatim in [1]"},
    {"text": "Margins compressed 80bps. [2]", "supported": True, "why": "stated in [2]"},
]
BAD = [
    {
        "text": "The CEO said margins improved. [2]",
        "supported": False,
        "why": "excerpt says compressed",
    },
]


def test_parse_bare_json():
    assert parse_judge_reply(_reply(GOOD)) == GOOD


def test_parse_fenced_json():
    fenced = f"```json\n{_reply(GOOD)}\n```"
    assert parse_judge_reply(fenced) == GOOD


@pytest.mark.parametrize(
    "bad",
    [
        "I think the answer is mostly fine.",  # prose, not JSON
        "{}",  # no sentences
        '{"sentences": []}',  # empty
        '{"sentences": [{"text": "x", "supported": "yes"}]}',  # non-bool
    ],
)
def test_parse_rejects_malformed(bad):
    with pytest.raises(ValueError):
        parse_judge_reply(bad)


def test_verdict_faithful_iff_all_supported():
    v = judge_verdict("q", "block", "ans", _reply(GOOD))
    assert v.status == "faithful" and v.n_sentences == 2 and not v.unsupported
    v = judge_verdict("q", "block", "ans", _reply(GOOD + BAD))
    assert v.status == "unfaithful" and len(v.unsupported) == 1
    assert v.unsupported[0]["why"] == "excerpt says compressed"


def test_unparseable_reply_is_judge_error_not_faithful():
    v = judge_verdict("q", "block", "ans", "Looks good to me!")
    assert v.status == "judge_error" and v.detail


def test_summarize_rates_over_judged_only():
    verdicts = [
        Verdict(question="a", status="faithful", n_sentences=2),
        Verdict(question="b", status="faithful", n_sentences=3),
        Verdict(question="c", status="unfaithful", n_sentences=2),
        Verdict(question="d", status="refused"),
        Verdict(question="e", status="judge_error"),
    ]
    s = summarize(verdicts)
    assert s["n_questions"] == 5 and s["judged"] == 3
    assert s["faithful_rate"] == round(2 / 3, 4)
    assert s["counts"]["refused"] == 1 and s["counts"]["judge_error"] == 1


def test_summarize_no_judged_answers():
    s = summarize([Verdict(question="a", status="refused")])
    assert s["faithful_rate"] is None
