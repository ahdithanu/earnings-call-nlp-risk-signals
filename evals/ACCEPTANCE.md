# Acceptance criteria — earnings-call NLP risk signals

Written 2026-12-15 for the cross-project production-readiness program (branch
`evals/prod-readiness`). **Honesty caveat**: unlike a greenfield project, this
repo's eval suite predates the program and dev-split results had already been
published in `evals/results/`. These criteria were therefore written with
partial knowledge of outcomes — they are verification checks, not blind
pre-registrations. Held-out numbers were re-measured in this program's session,
not newly revealed. Evaluation plan: `evals/README.md` (pre-existing).

## Critical

| ID | Criterion | Target |
|---|---|---|
| E1 | Q&A extraction never cuts prepared remarks into the Q&A measurement (contamination) | max contamination ≤ 0.1% per transcript; 0 false finds |
| E2 | Extraction abstains rather than guesses when no Q&A exists | 0 false finds on no-Q&A transcripts (correct_abstain only) |
| R1 | /ask router never refuses an in-scope question (false refusal) | 0 on dev, holdout, and shadow stream |

## Major

| ID | Criterion | Target |
|---|---|---|
| E3 | Boundary accuracy, dev | ≥ 95% within ±2 sentences |
| E4 | Boundary accuracy, holdout | ≥ 85% within ±2 sentences |
| R2 | Out-of-scope queries refused or clarified (never answered from corpus) | 0 fully missed; ≥ 80% hard-refused on dev |
| B1 | Current extractor beats the recorded pre-change baseline (reproduced by run in this session) | ≥ +10 points on dev within-tolerance rate |
| T1 | Full offline test suite green | 100% |

## Blocked in this environment (documented, not waived)

| ID | Criterion | Status |
|---|---|---|
| J1 | /ask answer faithfulness (LLM-as-judge, `evals/eval_ask_judge.py`) | requires ANTHROPIC_API_KEY; harness exits cleanly keyless. Must run keyed before any production claim about answer quality. |

## Standing caveats

- All extraction annotations and router labels are model-authored and
  unreviewed (`annotation_provenance` in every results file). Human review is
  required before an external "production ready" claim.
- The 30-transcript benchmark is difficulty-biased by design; rates do not
  estimate corpus-wide accuracy (`evals/README.md`).
