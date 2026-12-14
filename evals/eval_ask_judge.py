"""LLM-as-judge faithfulness eval for the generative /ask mode.

The lexical check_grounded gate (rag/generate.py) catches vocabulary
fabrication, but it is blind to semantic distortion built from the
excerpts' own words: wrong attribution ("the CEO said" when an analyst
asked it), inverted direction ("margins improved" vs "margins
compressed"), or stitching two excerpts into a claim neither makes. This
harness measures that residual risk with a second model as judge: for
each generated answer, the judge sees ONLY the retrieved excerpts and
the answer, and classifies every answer sentence as supported or not by
those excerpts.

What this does and does not measure
-----------------------------------
- It measures FAITHFULNESS (answer vs. its own retrieved context), not
  CORRECTNESS (answer vs. the world). A faithful answer over badly
  retrieved excerpts still scores well here; retrieval quality has its
  own evals.
- The judge is a model, not a human. Judge verdicts are informational,
  the same policy as every model-annotated set in evals/: a flagged
  answer is a lead for human review, not a conviction.
- Questions (evals/judge_questions.json) are model-authored, in-scope
  analyst-style prompts with no gold answers.

Running it
----------
    python -m evals.eval_ask_judge

Requires the RAG index on disk (RAG_INDEX_DIR or
data/processed/rag_index) and ANTHROPIC_API_KEY for both the generator
and the judge. Without the key it exits with a clear message — results
are pending a keyed environment; the parsing/aggregation logic is
covered by mocked tests (tests/test_ask_judge.py) so the harness itself
is verified offline.

Judge contract: strict JSON, one verdict per answer:
    {"sentences": [{"text": ..., "supported": true/false,
                    "why": "..."}, ...]}
An answer's verdict is faithful iff every sentence is supported. A judge
reply that does not parse is counted as judge_error, never silently
dropped and never counted as faithful.
"""

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

JUDGE_MODEL = os.environ.get("ASK_JUDGE_MODEL", "claude-opus-5-5")
MAX_JUDGE_TOKENS = 2048

QUESTIONS = Path("evals/judge_questions.json")
OUT_JSON = Path("results/ask_judge_eval.json")

JUDGE_SYSTEM = (
    "You are a strict faithfulness judge for a retrieval-augmented QA "
    "system over earnings-call transcripts. You are given numbered "
    "excerpts and an answer that claims to be based only on them. For "
    "EVERY sentence of the answer, decide whether the excerpts fully "
    "support it: the claim, its attribution (who said it), and its "
    "direction (improved vs worsened, up vs down). Citation markers "
    "like [2] tell you which excerpt the sentence leans on, but judge "
    "against all excerpts. Do not use outside knowledge; a true claim "
    "absent from the excerpts is UNSUPPORTED.\n"
    "Reply with ONLY this JSON, no prose, no code fences:\n"
    '{"sentences": [{"text": "<the sentence>", "supported": true, '
    '"why": "<one short clause>"}, ...]}'
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


@dataclass
class Verdict:
    question: str
    status: str  # faithful | unfaithful | refused | fallback | judge_error
    unsupported: list[dict] = field(default_factory=list)
    n_sentences: int = 0
    detail: str = ""


def parse_judge_reply(text: str) -> list[dict]:
    """Strict-ish parse: bare JSON or one fenced block. Raises ValueError."""
    raw = text.strip()
    m = _FENCE_RE.search(raw)
    if m:
        raw = m.group(1)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"judge reply is not JSON: {exc}") from exc
    sents = obj.get("sentences") if isinstance(obj, dict) else None
    if not isinstance(sents, list) or not sents:
        raise ValueError("judge reply lacks a non-empty 'sentences' list")
    for s in sents:
        if not isinstance(s, dict) or not isinstance(s.get("supported"), bool):
            raise ValueError("each sentence needs a boolean 'supported'")
    return sents


def judge_verdict(
    question: str, excerpts_block: str, answer_text: str, judge_reply: str
) -> Verdict:
    """Turn one judge reply into a Verdict (pure; the mocked-test surface)."""
    try:
        sents = parse_judge_reply(judge_reply)
    except ValueError as exc:
        return Verdict(question=question, status="judge_error", detail=str(exc))
    unsupported = [s for s in sents if not s["supported"]]
    return Verdict(
        question=question,
        status="faithful" if not unsupported else "unfaithful",
        unsupported=unsupported,
        n_sentences=len(sents),
    )


def summarize(verdicts: list[Verdict]) -> dict:
    counts: dict[str, int] = {}
    for v in verdicts:
        counts[v.status] = counts.get(v.status, 0) + 1
    judged = counts.get("faithful", 0) + counts.get("unfaithful", 0)
    return {
        "n_questions": len(verdicts),
        "counts": counts,
        "judged": judged,
        "faithful_rate": round(counts.get("faithful", 0) / judged, 4) if judged else None,
        "note": (
            "Judge is a model; verdicts are informational leads for human "
            "review, not ground truth. faithful_rate is over judged answers "
            "only (refusals/fallbacks/judge errors excluded, but counted)."
        ),
    }


def _judge_call(question: str, excerpts_block: str, answer_text: str) -> str:
    """One judge call. Isolated so tests can mock it."""
    import anthropic

    client = anthropic.Anthropic()
    user = (
        f"Excerpts:\n\n{excerpts_block}\n\nQuestion: {question}\n\n"
        f"Answer under judgment:\n{answer_text}"
    )
    response = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=MAX_JUDGE_TOKENS,
        output_config={"effort": "low"},
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in response.content if b.type == "text").strip()


def main() -> int:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print(
            "ANTHROPIC_API_KEY is not set: the generator and the judge both "
            "need it. The harness is ready; run it in a keyed environment. "
            "(Offline verification: python -m pytest tests/test_ask_judge.py)"
        )
        return 2

    from earnings_signals.rag import HybridIndex, get_embedder
    from earnings_signals.rag.answer import K_KEEP, K_RETRIEVE, retrieve
    from earnings_signals.rag.generate import _excerpts_block, generate_answer

    index_dir = os.environ.get("RAG_INDEX_DIR", "data/processed/rag_index")
    index = HybridIndex.load(index_dir)
    embedder = get_embedder("potion-base-8M")

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    verdicts: list[Verdict] = []
    for q in questions:
        ans = generate_answer(q, index, embedder)
        if ans.refused:
            verdicts.append(Verdict(question=q, status="refused", detail=ans.reason or ""))
            continue
        if ans.mode != "generative":
            verdicts.append(
                Verdict(question=q, status="fallback", detail=ans.fallback_reason or ans.mode)
            )
            continue
        # Re-run retrieval to rebuild the exact excerpt block the
        # generator saw (retrieval is deterministic for a fixed index).
        kept, _ = retrieve(q, index, embedder, k_retrieve=K_RETRIEVE, k_keep=K_KEEP)
        block = _excerpts_block(kept)
        reply = _judge_call(q, block, ans.answer or "")
        v = judge_verdict(q, block, ans.answer or "", reply)
        verdicts.append(v)
        print(f"{v.status:12} {q[:70]}")

    summary = summarize(verdicts)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {"summary": summary, "verdicts": [v.__dict__ for v in verdicts]},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n{json.dumps(summary, indent=2)}\nwrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
