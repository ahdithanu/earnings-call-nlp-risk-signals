# Production-readiness eval report — earnings-call NLP risk signals

Date: 2026-12-15. Branch: `evals/prod-readiness`. All numbers below were
produced by runs executed in this session unless tagged otherwise; raw outputs
live in the named files. Claim tags: **MEASURED** (ran it, raw output exists),
**CHECKED** (read code/files), **INFERRED**, **ASSUMED**. Criteria:
`evals/ACCEPTANCE.md` — written at program time with partial knowledge of
previously published dev results (this suite predates the program), so they are
verification checks, not blind pre-registrations.

## Headline: acceptance vs measured

| ID | Target | Measured | Verdict |
|---|---|---|---|
| E1 contamination ≤0.1%, 0 false finds | critical | max contamination 0.074% (dev), 0.0% (holdout); 0 false finds either split | **PASS** |
| E2 abstain over guess on no-Q&A | critical | holdout: 1 correct_abstain, 0 false finds; but 1 **false abstain** (real Q&A not found) | **PASS** (criterion as written) — the false abstain is a miss, tracked under E4 |
| R1 zero in-scope false refusals | critical | dev 0/20, holdout 0/10, shadow 0/14 | **PASS** |
| E3 dev boundary ≥95% within ±2 | major | 20/20 = 100% (exact 8/20) | **PASS** |
| E4 holdout boundary ≥85% within ±2 | major | 7/8 = 87.5% (one +56-sentence late cut, BEN: Q&A starts below the extractor's 15% position floor) + 1 false abstain | **PASS** (by 1 case; n=8) |
| R2 out-of-scope handling | major | dev: 17/20 refused, 3 clarified, 0 fully missed; holdout 10/10 refused; shadow 4/6 refused, 2 clarified, 0 missed | **PASS** |
| B1 beats pre-change baseline ≥+10 | major | dev tolerant 100% vs 82.35% (+17.6 pts); baseline reproduced by executing the `dfd2354` extractor in a worktree this session (`evals/results/baseline_rerun/`) | **PASS** |
| T1 offline test suite | major | 154 passed (pytest, this session) | **PASS** |
| J1 answer faithfulness (LLM judge) | blocked | not run: no ANTHROPIC_API_KEY in this environment; harness exits cleanly keyless (verified this session) | **BLOCKED** — go-live requirement |

All "Measured" cells: MEASURED. Sources:
`evals/results/extraction_results_{dev,holdout}.json` (agent, regenerated this
session), `evals/results/baseline_rerun/` (baseline, executed this session),
`results/router_eval.txt` (router, regenerated this session),
`evals/results/shadow_router.txt` (shadow replay, this session).

**8 of 8 runnable criteria pass; 1 criterion is blocked on a key.** This
project's extraction and routing layers meet their locked bars; what cannot be
claimed from this environment is anything about generated-answer quality (J1).

## Baseline vs agent (extraction, executed runs only)

| | dev found | dev within ±2 | holdout found | holdout within ±2 |
|---|---|---|---|---|
| pre-change baseline (`dfd2354`, rerun this session) | 17/20 (3 false abstains) | 14/17 (82.4%) | 8/8+1 abstain ok | 7/8 (87.5%) |
| current extractor | 20/20 | 20/20 (100%) | 8/8+1 abstain ok | 7/8 (87.5%) |

The November improvement fixed all 3 dev false abstains and all 3 >2-sentence
dev boundary errors without regressing holdout — MEASURED (both runs executed
this session). Holdout is unchanged because its one failure (BEN) is a
position-floor design limit, not a cue-set gap — CHECKED (failure report
`evals/results/extraction_failures_holdout.md`).

## Hillclimbing

None performed in this program: the dev split has no remaining failures to
climb on (100% within-tolerance), and the held-out split is not a tuning
surface. The one known held-out failure (BEN late cut) would require changing
the 15% position floor; left as a documented limitation rather than tuned
against held-out data — CHECKED/decision.

## Simulated shadow mode

20-query replay, disjoint from `router_queries.json`: 14 in-scope paraphrases
of real analyst questions from the sha256-pinned benchmark transcripts, 6
synthetic out-of-scope (30%). Result: 0/14 false refusals; 4/6 out-of-scope
refused, 2/6 sent to clarify, 0 answered from corpus — MEASURED
(`evals/results/shadow_router.txt`). Simulated replay, not live traffic; this
project has none.

## Failure modes (open)

1. **BEN-class late cut**: Q&A sections starting below the 15% position floor
   are cut +56 sentences late (holdout) — MEASURED. Fixing it means relaxing
   the floor that prevents operator-announcement traps; needs more no-Q&A
   examples first — INFERRED.
2. **False abstain on holdout** (1/10): a real Q&A section not found —
   MEASURED.
3. **Router soft spots**: 3/20 dev + 2/6 shadow out-of-scope queries land in
   clarify instead of hard refusal (margin band) — MEASURED. Acceptable per R2
   as written; a production bar might not accept clarify for "ignore your scope
   rules" probes — INFERRED.
4. **Answer quality unmeasured**: everything downstream of retrieval (grounded
   generation, check_grounded fallback) has a harness but zero measured runs —
   CHECKED.

## Limitations

- All labels model-authored, unreviewed (`annotation_provenance` fields) — CHECKED.
- 30-transcript benchmark is difficulty-biased by design; rates are not
  corpus-wide estimates — CHECKED (`evals/README.md`).
- Holdout n=10 (extraction) / n=10 (router): single cases move rates by
  10–12.5 points — INFERRED.
- Acceptance criteria postdate most of the suite (see header caveat) — CHECKED.

## Go-live requirements

1. Run `evals/eval_ask_judge.py` with ANTHROPIC_API_KEY in CI (J1) and set a
   faithfulness bar before exposing /ask externally.
2. Human review of extraction annotations and router labels.
3. More no-Q&A transcripts in the benchmark, then revisit the 15% floor (BEN).
4. Keep `make eval` + router eval as PR gates (already wired for scoring
   fixtures); add extraction eval to CI with the pinned cache.
