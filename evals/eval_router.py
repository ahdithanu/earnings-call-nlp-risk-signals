"""Router evaluation: confusion matrix + margin sweep for the /ask router.

Runs the production router (potion embedder, the exemplar anchors in
earnings_signals/rag/router.py) over the labeled queries in
evals/router_queries.json. The dev half drives the MARGIN sweep; the
holdout half is scored once at the shipped MARGIN and never used for
tuning. Three-way predictions against two-way labels:

  in_scope  -> corpus_qa OK | ambiguous OK (proceeds, flagged) |
               out_of_scope = FALSE REFUSAL (the error that matters most:
               a legitimate user turned away)
  out_of_scope -> out_of_scope OK | ambiguous = LEAK (proceeds to
               retrieval, where the KB-refusal still backstops) |
               corpus_qa = MISS

Labels are model-authored and unreviewed (see the JSON's provenance
note), so these numbers are informational, same policy as the extraction
benchmark. Writes results/router_eval.txt.

Usage: python -m evals.eval_router
"""

import io
import json
from collections import Counter
from pathlib import Path

from earnings_signals.rag.embedding import get_embedder
from earnings_signals.rag.router import CORPUS_QA, MARGIN, OUT_OF_SCOPE, Router

QUERIES = Path("evals/router_queries.json")
OUT_TXT = Path("results/router_eval.txt")

report = io.StringIO()


def emit(*args) -> None:
    print(*args)
    print(*args, file=report)


def score_split(router: Router, items: list[dict], margin: float) -> dict:
    counts: Counter = Counter()
    errors = []
    for item in items:
        r = router.route(item["q"])
        if r.margin >= margin:
            pred = CORPUS_QA
        elif r.margin <= -margin:
            pred = OUT_OF_SCOPE
        else:
            pred = "ambiguous"
        counts[(item["label"], pred)] += 1
        bad = (item["label"] == "in_scope" and pred == OUT_OF_SCOPE) or (
            item["label"] == "out_of_scope" and pred == CORPUS_QA
        )
        if bad:
            errors.append((item["label"], pred, r.margin, item["q"]))
    n_in = sum(v for (lab, _), v in counts.items() if lab == "in_scope")
    n_out = sum(v for (lab, _), v in counts.items() if lab == "out_of_scope")
    return {
        "counts": counts,
        "n_in": n_in,
        "n_out": n_out,
        "false_refusals": counts[("in_scope", OUT_OF_SCOPE)],
        "catch": counts[("out_of_scope", OUT_OF_SCOPE)],
        "miss": counts[("out_of_scope", CORPUS_QA)],
        "errors": errors,
    }


def print_split(name: str, s: dict) -> None:
    emit(f"\n--- {name} ---")
    emit(f"{'label':<14}{'corpus_qa':>11}{'ambiguous':>11}{'out_of_scope':>14}")
    for lab in ("in_scope", "out_of_scope"):
        row = [s["counts"][(lab, p)] for p in (CORPUS_QA, "ambiguous", OUT_OF_SCOPE)]
        emit(f"{lab:<14}{row[0]:>11}{row[1]:>11}{row[2]:>14}")
    emit(
        f"false refusals (in-scope turned away): {s['false_refusals']}/{s['n_in']}  |  "
        f"out-of-scope caught: {s['catch']}/{s['n_out']}  |  "
        f"out-of-scope fully missed: {s['miss']}/{s['n_out']}"
    )
    for lab, pred, m, q in s["errors"]:
        emit(f"  ERROR {lab} -> {pred} (margin {m:+.3f}): {q!r}")


def main() -> None:
    data = json.loads(QUERIES.read_text(encoding="utf-8"))
    router = Router(get_embedder("potion-base-8M"))

    emit("=== /ask intent-router evaluation (production embedder) ===")
    emit(f"anchors: {len(router._in)} in-scope, {len(router._out)} out-of-scope exemplars")
    emit("labels: model-authored, unreviewed — informational numbers")

    emit("\nmargin sweep (dev split): false_refusals | caught | missed")
    for m in (0.0, 0.02, 0.04, 0.06, 0.08, 0.12):
        s = score_split(router, data["dev"], m)
        marker = "  <- shipped" if abs(m - MARGIN) < 1e-9 else ""
        emit(
            f"  margin {m:.2f}:  {s['false_refusals']}/{s['n_in']} | "
            f"{s['catch']}/{s['n_out']} | {s['miss']}/{s['n_out']}{marker}"
        )

    print_split(f"dev (margin={MARGIN})", score_split(router, data["dev"], MARGIN))
    print_split(f"holdout (margin={MARGIN})", score_split(router, data["holdout"], MARGIN))

    OUT_TXT.write_text(report.getvalue() + "\n", encoding="utf-8")
    print(f"\nwrote {OUT_TXT}")


if __name__ == "__main__":
    main()
