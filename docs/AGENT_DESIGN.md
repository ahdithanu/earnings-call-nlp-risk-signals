# Agent design: the `/ask` pipeline as a governed agent

This document describes the question-answering pipeline behind `POST /ask`
as what it actually is: a small, fully-deterministic-where-possible agent
with explicit guardrails at every stage. Each stage names the code that
implements it and the eval harness that measures it. The last section maps
the same architecture onto Salesforce Agentforce concepts, since the
pattern transfers directly.

Design stance: **every stage prefers refusing or degrading honestly over
answering confidently.** The pipeline never fabricates — each guardrail's
failure mode is "say less," not "make something up."

## Pipeline

```
question
   │
   ▼
1. INTENT ROUTER          earnings_signals/rag/router.py
   │  corpus_qa ──────────────────► proceed
   │  ambiguous ──────────────────► proceed, flagged in response
   │  out_of_scope ───────────────► templated refusal, ZERO retrieval
   ▼
2. RETRIEVAL (permission-masked)   earnings_signals/rag/index.py
   │  hybrid dense (model2vec) + BM25, RRF fusion
   │  optional ticker mask applied BEFORE ranking, not after
   ▼
3. GROUNDING GATE                  earnings_signals/rag/answer.py
   │  calibrated dense-similarity refusal threshold:
   │  below it ───────────────────► honest "not in corpus" refusal
   ▼
4. ANSWER GENERATION
   │  extractive mode (default): verbatim quotes + citations, no LLM
   │  generative mode: LLM constrained to retrieved context only,
   │                   NOT_IN_CONTEXT refusal token honored
   ▼
5. OUTPUT VALIDATION               earnings_signals/rag/generate.py
   │  check_grounded: every generated sentence must have lexical
   │  support in a cited chunk, or ───► fall back to extractive answer
   ▼
response: answer + citations + route + caveat (always attached)
```

### 1. Intent router (`earnings_signals/rag/router.py`)

The retrieval refusal threshold (stage 3) catches gibberish — questions
with no footing in the corpus. What it structurally cannot catch is a
lexically-overlapping off-topic question: "best recipe for banana bread?"
legitimately retrieves McCormick executives discussing recipe mixes (a
real failure observed during benchmark work). Scope is an **intent**
property, not a retrieval property, so it gets its own classifier in
front of retrieval.

Mechanism: embed the question with the same embedder the index uses,
compare against two small exemplar sets (20 in-scope, 20 out-of-scope),
score each class as the mean of its top-2 cosine similarities, decide on
the margin. Deterministic, no extra model, sub-millisecond after embedder
warmup. The out-of-scope exemplars include a prompt-injection example, so
instruction-override attempts route to refusal before any retrieval or
generation happens.

Asymmetric by design: `out_of_scope` requires clearing a margin;
`ambiguous` **proceeds** (flagged in the response) because a false
refusal — turning away a legitimate user — is worse than a caveated
answer, and stage 3 still backstops junk.

Eval: `evals/router_queries.json` (40 dev / 20 holdout labeled queries,
disjoint from the exemplars) scored by `python -m evals.eval_router` →
`results/router_eval.txt`. The margin was chosen on the dev split only;
at the shipped setting the dev confusion matrix shows 0/20 false
refusals, 17/20 out-of-scope caught outright, 0 fully missed, and the
holdout (touched once, after the margin was fixed) shows 0/10 false
refusals and 10/10 caught. Labels are model-authored and unreviewed, so
these are informational numbers, same policy as the extraction benchmark.

### 2. Permission-masked retrieval (`earnings_signals/rag/index.py`)

Hybrid retrieval: dense (model2vec potion-base-8M, 256-dim) + a
self-contained BM25, fused with reciprocal-rank fusion. The important
guardrail is **where the ticker filter sits**: a ticker mask restricts
the candidate set *before* ranking. Filtering after ranking lets
off-limits content influence scores and leak through ties; filtering
before ranking is the retrieval-level equivalent of row-level security —
content outside the mask is invisible to the ranker, not merely demoted.

### 3. Grounding gate (`earnings_signals/rag/answer.py`)

If the best dense similarity falls below a calibrated threshold, the
service refuses with an explicit reason instead of answering from weak
context. The threshold was calibrated against the real corpus (refusal
behavior is part of the eval suite), not picked to look good.

### 4. Two answer modes

- **Extractive (default):** verbatim quoted spans with per-quote
  citations (ticker, quarter, speaker). No LLM anywhere in the path, so
  there is nothing to hallucinate; worst case is an unhelpful quote.
- **Generative (opt-in):** an LLM synthesizes an answer from the
  retrieved chunks only. The prompt instructs it to emit a
  `NOT_IN_CONTEXT` token rather than improvise, and that token is
  honored as a refusal upstream.

### 5. Output validation (`earnings_signals/rag/generate.py`)

Generative answers do not ship on trust: `check_grounded` requires every
generated sentence to have lexical support (≥ 0.4 token overlap) in a
cited chunk. A failed check does not error — it **falls back to the
extractive answer**, so the user always gets something grounded.

### Cross-cutting honesty rules

- Every response carries a caveat naming the corpus and its limits.
- Refusals state *why* (routed out of scope vs. not found in corpus) —
  distinguishable failure modes, separately countable in logs.
- The `route` field exposes the router's decision and scores in every
  response, so downstream consumers can audit routing drift.

## Eval harnesses (one per failure mode)

| Failure mode | Harness | Output |
|---|---|---|
| Q&A boundary extraction drift | `evals/run_extraction_eval.py`, 30-transcript benchmark, frozen dev/holdout split | `evals/results/` |
| Scoring arithmetic regressions | `tests/test_scoring_fixtures.py`, 15 hand-calculated fixtures, run in CI | CI gate |
| Router false refusals / scope leaks | `python -m evals.eval_router` | `results/router_eval.txt` |
| Retrieval refusal calibration | refusal-threshold tests in the eval suite | CI gate |
| Generative faithfulness | LLM-as-judge harness (requires an API key at runtime) | see `evals/` |

The common policy: thresholds are declared before runs, annotation
provenance is stated honestly (model-authored labels are never described
as human-reviewed), and holdout splits are frozen before any tuning.

## Mapping to Salesforce Agentforce

The pipeline is a from-scratch implementation of the same layered
architecture Agentforce productizes. Translating each stage:

| This project | Agentforce concept | Notes |
|---|---|---|
| Intent router (`router.py`) | **Topic classification** | Agentforce routes each utterance to a Topic by intent; out-of-scope → off-topic deflection. Our exemplar-margin router is a minimal transparent version of the same gate, with a measured confusion matrix. |
| Templated refusal, zero retrieval | **Off-topic / escalation response** | Deflect before any action runs — same principle: the cheapest, safest guardrail is the one before the tool call. |
| `/score`, `/ask` endpoints | **Actions (invocable actions / Flows)** | Deterministic, typed, individually testable units the agent can invoke. Keeping actions pure (no hidden state, explicit inputs/outputs) is what makes the eval harnesses possible. |
| Hybrid index + ticker mask | **Data Cloud retriever (RAG)** | Agentforce retrievers ground answers in indexed business data; the pre-ranking ticker mask corresponds to retriever-level permission filtering (row-level security before ranking, not after). |
| Grounding gate + `check_grounded` + extractive fallback | **Trust layer (grounding & toxicity checks)** | Validate the generation against its sources, degrade to a safer mode on failure rather than erroring or shipping unverified text. |
| Injection exemplar routed to refusal | **Prompt-injection defenses** | Treat instruction-override attempts as an *intent class*, caught by the router before they reach the LLM. |
| `evals/` + frozen holdouts + CI fixtures | **Agentforce Testing Center** | Batch-test the agent against labeled utterances with confusion-matrix outputs; our harnesses are the same discipline, self-hosted. |

The transferable lesson: an agent is trustworthy not because its model is
good but because **every stage has a measured failure mode and a safe
default**. That property is architecture, not model choice, which is why
it survives translation between a from-scratch Python stack and a
platform like Agentforce.
