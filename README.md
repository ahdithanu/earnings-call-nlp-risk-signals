# Earnings Call NLP Risk Signals

**Detecting Hedging Language in Corporate Communications**

[![CI](https://github.com/ahdithanu/earnings-call-nlp-risk-signals/actions/workflows/ci.yml/badge.svg)](https://github.com/ahdithanu/earnings-call-nlp-risk-signals/actions/workflows/ci.yml)
[![Weekly refresh](https://github.com/ahdithanu/earnings-call-nlp-risk-signals/actions/workflows/refresh-signals.yml/badge.svg)](https://github.com/ahdithanu/earnings-call-nlp-risk-signals/actions/workflows/refresh-signals.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Explorer](https://img.shields.io/badge/explorer-live-2ea44f)](https://ahdithanu.github.io/earnings-call-nlp-risk-signals/)

An NLP pipeline that measures uncertainty and hedging language in earnings call transcripts and tests whether it predicts near-term earnings. Uses the Loughran-McDonald finance-specific lexicon over the Q&A sections of the full S&P 500's earnings calls — all 11 GICS sectors, 494 companies, 2013–2025.

```mermaid
flowchart LR
    DS[("HF dataset\n20,681 transcripts")] --> BF["build_features\nQ&A / exec / role isolation\n+ negation-aware LM scoring"]
    BF --> PQ[("feature parquet\n20,350 × 68")]
    PQ --> QG{"data-quality\ngate"}
    QG --> AN["panel analyses\nFE regressions, robustness"] --> RES[("results/")]
    QG --> WL["watchlist\nout-of-sample z-scores"]
    RES --> WEB["static explorer\nGitHub Pages"]
    WL --> WEB
    WL --> API["FastAPI service\n/score /ask /signals /healthz\n(Docker, GHCR)"]
    DS --> RAG[("rag index\n55k exec-answer chunks\nBM25 + dense, RRF-fused")]
    RAG --> API
    CRON["weekly cron\n+ failure alerts"] -.refreshes.-> WL
    CRON -.redeploys.-> WEB
```

## Why This Matters

Earnings calls contain signals beyond the numbers. Executives hedge when they're uncertain — and the unscripted Q&A exchange reveals more than prepared remarks. This project quantifies that hedging systematically and asks the question that matters: does it actually predict anything?

## Key Finding

Tested on 19,081 company-quarters across 494 S&P 500 companies (2013–2025):

- **Elevated hedging is a real, but modest, market-wide bearish signal.** When a company's Q&A uncertainty density rises one standard deviation above its own norm, next-quarter trailing-12M EPS growth comes in about **0.55 percentage points lower** (t = −3.87, ticker fixed effects, ticker-clustered SEs). It survives quarter fixed effects (−0.29pp, t = −2.08, p = 0.038), so it is not just market-wide bad times — though absorbing calendar shocks halves it.
- **The signal lives in executive speech — specifically the CEO's.** Scoring only executive answers (analyst questions stripped out) gives a slightly *stronger* effect than the whole Q&A (−0.34pp vs −0.29pp under ticker+quarter FE). Splitting executives by role: **CEO hedging carries the signal (−0.57pp, p = 0.001); CFO hedging carries none (−0.17pp, p = 0.29)**, CEO and CFO hedging are nearly uncorrelated (r = 0.19), and the CEO effect holds in both transcript-format eras and when both enter jointly. See [`results/exec_roles_analysis.txt`](results/exec_roles_analysis.txt).
- **It overlaps with directional tone — the honest caveat, larger at market scale.** Under ticker FE the uncertainty effect survives each LM tone control individually (−0.32 to −0.54pp, all p < 0.05). Under the stricter ticker+quarter FE it slips below significance once negative (p = 0.23) or positive (p = 0.21) tone is absorbed, and all four controls jointly leave ≈ −0.07pp (n.s.). Directional tone is the stronger channel market-wide — negative ≈ −1.1 to −1.7pp, positive ≈ +0.8 to +1.1pp per SD — with hedging adding modest incremental signal.
- **It is the level that predicts, not the trend.** The standing hedging *level* carries the signal (−0.67pp, p = 0.004, ticker FE); the quarter-over-quarter *change* adds none (momentum ≈ +0.06, p = 0.64).
- **Per-company correlations are weak but collectively real.** Across 480 tickers with 12+ quarters, correlations center near zero (mean r = −0.045), yet 45/480 clear p < 0.05 — about double the ≈24 expected by chance. An earlier version of this project reported strong per-company correlations (NVDA +0.96, MSFT −0.58) from ~3 quarters of data; on 40+ quarters those numbers do not replicate. Small samples tell vivid stories; panels tell true ones.

Full output: [`results/uncertainty_growth_analysis.txt`](results/uncertainty_growth_analysis.txt) · [`results/per_ticker_correlations.csv`](results/per_ticker_correlations.csv) · [`results/execqa_robustness.txt`](results/execqa_robustness.txt).

## Where is the signal concentrated?

Per-sector ticker-fixed-effects estimates ([`scripts/analyze_cross_sector.py`](scripts/analyze_cross_sector.py)) show the market-wide effect is **real but uneven**:

- Strongest in **Information Technology** (−0.89pp, p = 0.003) — where this project's first, narrower version found it — and also significantly negative in **Financials** (−0.53pp, p = 0.003) and **Consumer Staples** (−0.43pp, p = 0.026). Negative in **8 of 11 sectors**.
- **Absent** in Health Care, Energy, and Materials (flat/positive, non-significant) — plausibly real economics: commodity-price-driven and binary-clinical-event businesses have uncertainty structures that executive hedging does not proxy the same way.

Full table: [`results/cross_sector_robustness.txt`](results/cross_sector_robustness.txt) · [`results/cross_sector.csv`](results/cross_sector.csv).

## Price outcomes (post-call drift)

Does hedging predict the *stock*, not just EPS? [`scripts/fetch_prices.py`](scripts/fetch_prices.py) builds a post-call return outcome — the immediate 5-day reaction and the ~1-quarter drift — and [`scripts/analyze_price_drift.py`](scripts/analyze_price_drift.py) runs the *same* fixed-effects test with the return as the outcome. The price source is pluggable ([`earnings_signals/price_providers.py`](earnings_signals/price_providers.py)): set **`FMP_API_KEY`** ([Financial Modeling Prep](https://financialmodelingprep.com/) — bulk-friendly, one run covers the panel) **and/or `ALPHAVANTAGE_API_KEY`** ([Alpha Vantage](https://www.alphavantage.co/) — whose free tier is ~25 requests/day, so the fetch is *resumable*: rerun to accumulate coverage). `auto` prefers FMP when present. The drift math and the response parsing are unit-tested; because the live fetch needs a key and open egress, it runs via the `price-outcomes` GitHub Actions workflow — add either secret (Settings → Secrets and variables → Actions) and dispatch it. Results land in `results/price_drift.txt`.

## Forward-Looking Signals

`scripts/latest_signals.py` turns the panel finding into a monitoring view: each ticker's most recent call is z-scored against that company's *prior* calls only (strictly out-of-sample), producing a watchlist of names whose executives are hedging unusually hard right now — [`results/latest_uncertainty_signals.csv`](results/latest_uncertainty_signals.csv). Each ticker's series is the validated panel **extended by the calibrated recent layer** (the Rogersurf live source, plus Alpha Vantage direct-API transcripts mapped from fiscal to calendar quarters with the per-ticker offset the panel itself implies), so the watchlist scores the genuinely latest call during earnings season; a `source` column records where each latest call came from, and `quarters_behind` flags stale tickers.

**Explore it:** `web/` is a static, self-contained explorer — per-company density-vs-growth charts for all 494 tickers, a **"hedging now" watchlist** ranking who is hedging most versus their own history (out-of-sample), and the panel result up top, live at [ahdithanu.github.io/earnings-call-nlp-risk-signals](https://ahdithanu.github.io/earnings-call-nlp-risk-signals/). The validated panel ends at 2025Q1; `scripts/fetch_recent_signals.py` extends each company's density series through 2026Q2 using a live transcript source ([Rogersurf/earnings-call-transcripts](https://huggingface.co/datasets/Rogersurf/earnings-call-transcripts)), calibrated to the panel's density scale on the ~90 company-quarters the two sources share (corr 0.94). The Alpha Vantage layer joins the same way, with its own calibration estimated on a fixed set of panel-era calls the fetcher pulls once — and the layer is **skipped loudly until that calibration gate is met**, never shipped on the wrong scale. Those recent quarters carry the hedging signal only — their next-quarter EPS is not yet realized — and never enter the regression. Regenerate the page with `scripts/export_web_data.py`.

## Scoring API

The scorer behind the pipeline is also a deployable service (`earnings_signals/api.py`):

```bash
make serve                       # local:  uvicorn earnings_signals.api:app --reload
docker compose up                # containerized, live-reload
docker pull ghcr.io/ahdithanu/earnings-signals-api:latest   # published on version tags
```

- `POST /score` — negation-aware uncertainty + LM tone densities for every scope derivable from the submitted text (full / Q&A / executive-only / CEO / CFO), with isolation flags and role provenance
- `GET /signals` — the latest hedging watchlist
- `GET /insight/{ticker}` — the **insight readout**: the numbers as sentences — level vs the company's own history, whether the CEO or CFO drove it, hedging-vs-bad-news character, the terms responsible, and the highest-density executive quotes as receipts. Composed deterministically from the data (`earnings_signals/insights.py`), so it is testable and cannot hallucinate; the same readouts power the explorer's per-company cards and [`results/weekly_brief.md`](results/weekly_brief.md). Rebuild with `make insights`.
- `POST /ask` — **grounded Q&A over the transcripts** (see the next section)
- `GET /healthz` — liveness + lexicon sanity; interactive docs at `/docs`

Point the explorer's `signals-api` meta tag at a deployed instance and the site gains a live "score your own text" section (it stays fully static otherwise).

**Hardening** (all opt-in, open demo mode by default): set `API_KEYS` to require `X-API-Key` on POST endpoints, `RATE_LIMIT_PER_MINUTE` for per-IP throttling (default 30), and access logs are structured JSON with request bodies never logged. Threat model, known limitations, and the supply-chain CI (pip-audit + CodeQL + dependabot) are documented in [`SECURITY.md`](SECURITY.md).

## Ask the Transcripts (grounded Q&A)

`POST /ask` answers natural-language questions over the earnings corpus — *"What is Apple saying about AI features on the iPhone?"* returns verbatim Tim Cook quotes across three quarters, each with a citation. The design (`earnings_signals/rag/`) is a complete retrieval-augmented pipeline with every choice measured, not assumed:

- **Ingestion mirrors the pipeline's two-layer split, plus a direct API path:** chunks come from the validated panel source up to its watermark, from the live Rogersurf source beyond it (strictly newer quarters per ticker — no double-counting), and — when an `ALPHAVANTAGE_API_KEY` secret is set — from Alpha Vantage's `EARNINGS_CALL_TRANSCRIPT` API as a gap-filler for calls the datasets haven't picked up yet (days-after-the-call freshness; the fetch is budget-limited and resumable; a dedicated daily workflow drains the queue at the free tier's ~25 req/day, ~175 transcripts/week during earnings season). So `/ask` quotes the **current earnings season**, not a frozen snapshot: ~54k chunks across the last 6 quarters. The dataset sources use different transcript formats (Seeking Alpha `Name :` turns vs Motley Fool `Name / -- / Title` headers), auto-detected per call — measured coverage 98% of live calls; Alpha Vantage returns pre-segmented speaker turns that need no parsing at all.
- **Chunking is structure-aware:** the retrieval unit is one executive answer in the Q&A — the same speaker-turn attribution the feature pipeline uses — carrying ticker/sector/quarter/speaker/source metadata. Scope is a one-line config; the artifact records it in `meta.json`.
- **Retrieval is hybrid:** BM25 (exact terms: tickers, "tariffs", product names) fused with dense embeddings (paraphrase) by reciprocal rank fusion. The embedder is model2vec's `potion-base-8M` — static embeddings with pure-numpy inference, a deliberate trade: ~30MB of weights instead of a ~2GB torch stack, with BM25 fusion recovering most of the quality gap.
- **Retrieval is measured:** [`results/rag_eval.txt`](results/rag_eval.txt) (rebuild with `make rag-eval`) reports recall@K and MRR for bm25/dense/hybrid on a synthetic query-inversion set — hybrid hits **100% call-level recall@10** (dense alone: 84%) — so K and fusion are tuned numbers, not guesses.
- **Answers are structurally grounded:** the default (extractive) mode composes ONLY verbatim corpus sentences, each cited `[n]` to its chunk — the same no-hallucination-by-construction philosophy as the insight readouts. Out-of-knowledge-base questions are **refused** (threshold calibrated on measured junk-vs-real score distributions: 25/25 junk refused, 50/50 real questions answered).
- **Generative mode (`"generate": true`):** when the server has an `ANTHROPIC_API_KEY`, Claude composes a fluent 2–4 sentence answer **strictly from the retrieved excerpts** — cite-or-refuse prompting (the model must answer `NOT_IN_CONTEXT` when the excerpts don't contain it), then a deterministic **groundedness check** on the output: every `[n]` must name a real excerpt, every sentence must be cited, and each sentence's content words must actually appear in the excerpts it cites. Any violation discards the generation and serves the extractive answer with the reason in `fallback_reason` — the service degrades to verbatim quotes, never to unverified prose. Tests mock the model call, so CI stays hermetic and keyless.
- **Permissions are enforced at retrieval:** ticker filters mask documents *before* ranking, so an entitlement-scoped caller's excluded documents never reach scoring — not post-filtered from the response.
- **An intent router guards the front door:** scope is an intent property, not a retrieval property — "best banana bread recipe?" legitimately retrieves McCormick executives discussing recipe mixes, so an embedding-similarity router (`earnings_signals/rag/router.py`) classifies each question against labeled exemplar sets *before* any retrieval: out-of-scope (including prompt-injection attempts) gets a templated refusal with zero retrieval; ambiguous proceeds, flagged in the response's `route` field. Measured on a labeled dev/holdout query set ([`results/router_eval.txt`](results/router_eval.txt), rebuild with `python -m evals.eval_router`): zero false refusals on both splits, 17/20 dev and 10/10 holdout out-of-scope questions caught outright, none fully missed. The full pipeline-as-agent design — every guardrail stage, its eval harness, and a mapping onto Salesforce Agentforce concepts — is in [`docs/AGENT_DESIGN.md`](docs/AGENT_DESIGN.md).
- **Generative faithfulness has its own eval:** the lexical groundedness check can't catch semantic distortion built from the excerpts' own words (wrong attribution, inverted direction), so `python -m evals.eval_ask_judge` runs an LLM-as-judge harness that classifies every generated sentence as supported/unsupported by its retrieved excerpts. The parsing and aggregation are covered by offline tests; live judge runs require `ANTHROPIC_API_KEY`.

The index is a **weekly-refreshed build artifact, not a committed file**: the Monday refresh workflow rebuilds it from both sources and publishes it to the rolling [`rag-index` release](https://github.com/ahdithanu/earnings-call-nlp-risk-signals/releases/tag/rag-index); Docker/CI builds bake it into the image.

```bash
make rag-fetch   # download the latest published index (stdlib-only script)
make rag-index   # ...or rebuild it from the sources yourself
curl -s localhost:8000/ask -X POST -H 'content-type: application/json' \
  -d '{"question": "What are executives saying about tariff impacts?", "k": 5}'
```

**AWS deployment** is fully codified: [`infra/aws/bootstrap.yaml`](infra/aws/bootstrap.yaml) (ECR + a GitHub-OIDC deploy role, applied once in CloudFormation — no AWS keys anywhere) and the [`Deploy to AWS`](.github/workflows/deploy-aws.yml) workflow, which builds to ECR and runs the service on App Runner with `/healthz` health checks. Walkthrough: [`docs/DEPLOY_AWS.md`](docs/DEPLOY_AWS.md).

## Production readiness

A cross-project production-readiness pass ([`evals/EVAL_REPORT.md`](evals/EVAL_REPORT.md),
branch `evals/prod-readiness`) scored this repo against locked acceptance
criteria ([`evals/ACCEPTANCE.md`](evals/ACCEPTANCE.md)): **8 of 8 runnable
criteria pass** — zero in-scope false refusals on dev/holdout/shadow, 100%
dev boundary accuracy within ±2 sentences (87.5% held-out, n=8), zero
contamination violations, and +17.6 points over the reproduced pre-change
baseline — with one criterion **blocked**: answer faithfulness (LLM-judge)
needs an API key and has never been measured, so no claim is made about
generated answer quality. All labels are model-authored and unreviewed; the
criteria postdate most of the suite and the report says so.

## Methodology

**Measurement accuracy is evaluated separately from statistical robustness**: [`evals/`](evals/README.md) holds a 30-transcript extraction benchmark with independently annotated Q&A boundaries (provenance-tracked, dev/holdout split) and a hand-calculated scoring-correctness gate that runs in CI. Robustness checks tell you a signal survives noise; the eval suite measures whether the extraction and the counting are right in the first place.

1. **Data:** [glopardo/sp500-earnings-transcripts](https://huggingface.co/datasets/glopardo/sp500-earnings-transcripts) — 20,681 S&P 500 earnings-call transcripts with quarter keys, GICS sector, and trailing/forward 12-month EPS. The panel is the full S&P 500 — all 11 GICS sectors, 494 tickers, 20,350 deduplicated company-quarters (GOOG and NWS dropped as duplicate share classes carrying the same calls as GOOGL/NWSA). The universe is defined in one place (`earnings_signals/universe.py`); the site's headline counts are derived from the data, so changing the universe is a single edit plus a rerun — no hardcoded numbers to chase.
2. **Q&A isolation:** transcripts are a single speaker-prefixed string, so the Q&A boundary is found by position-aware markers (explicit "Question-and-Answer Session" header, falling back to the operator's first-question handoff; intro announcements are ignored). 98% of transcripts split cleanly; the rest are flagged rather than silently mis-scored. Within the Q&A, speaker attribution (roster + prepared-remarks speakers) isolates **executive-only answers** (98%), and roster titles or IR-intro prose assign **CEO/CFO roles** (95.6%; parsed names validated at 87.7% surname continuity across the dataset's 2018/2019 format change, most mismatches being genuine executive transitions — [`results/role_name_continuity.txt`](results/role_name_continuity.txt)).
3. **Uncertainty scoring:** negation-aware matching against the full 297-term Loughran-McDonald uncertainty category — "no material risk" does not count as risk. Density = uncertainty terms per 100 tokens, computed for five scopes: full call, Q&A section, executive-only answers, CEO answers, CFO answers.
4. **Outcome variable:** next-quarter trailing-12M EPS growth, with a calendar-gap guard so a missing quarter yields NaN instead of a fabricated "next quarter."
5. **Analysis:** per-ticker correlation sweep (Pearson + Spearman), ticker fixed-effects panel regression with ticker-clustered standard errors, growth-context test, lead-lag comparison, tone-control regressions against the other LM categories (negative, positive, litigious, constraining), and a hedging-momentum (level vs. QoQ change) check. Growth winsorized at 1%/99%; Q&A sections under 500 tokens excluded.

## Repository Structure

```
├── data/processed/
│   ├── sp500_uncertainty_features.parquet  # 20,350 rows × 68 cols: ids + metrics, no transcript text
│   └── recent_uncertainty_signals.parquet  # calibrated 2025Q2–2026 density for the explorer
├── results/
│   ├── uncertainty_growth_analysis.txt     # headline analysis output
│   ├── per_ticker_correlations.csv         # all 480 per-ticker correlations
│   ├── cross_sector_robustness.txt         # per-sector heterogeneity of the panel effect
│   ├── cross_sector.csv                    # per-sector coefficients
│   ├── execqa_robustness.txt               # exec-only vs full-Q&A scoring comparison
│   ├── exec_roles_analysis.txt             # whose hedging carries the signal: CEO vs CFO
│   ├── role_name_continuity.txt            # parsed exec names validated across format change
│   ├── latest_uncertainty_signals.csv      # latest call per ticker, scored vs own history
│   └── panel_stats.json                    # derived headline stats (n, coefs, p) the site reads
├── scripts/
│   ├── inspect_dataset.py                  # Step 1: schema inspection (run before mapping fields)
│   ├── build_features.py                   # Steps 2–6: dataset → feature parquet
│   ├── fetch_recent_signals.py             # calibrated 2025Q2–2026 density (explorer only)
│   ├── analyze_uncertainty_growth.py       # panel analysis
│   ├── analyze_cross_sector.py             # per-sector heterogeneity breakdown
│   ├── analyze_execqa_robustness.py        # exec-only vs full-Q&A robustness
│   ├── analyze_exec_roles.py               # CEO-vs-CFO role analysis
│   ├── validate_role_names.py              # cross-reference parsed exec names
│   ├── fetch_prices.py                     # post-call prices (FMP or Alpha Vantage)
│   ├── analyze_price_drift.py              # does hedging predict returns, not just EPS?
│   ├── latest_signals.py                   # forward-looking monitoring report
│   ├── build_rag_index.py                  # chunk + embed exec answers → retrieval index
│   ├── eval_rag.py                         # recall@K / MRR / refusal eval → results/rag_eval.txt
│   └── export_web_data.py                  # renders self-contained web/index.html from the parquet
├── web/                                    # self-contained explorer: index.template.html (source) → index.html (generated, data inlined)
├── earnings_signals/
│   ├── lexicon.py                          # LM lexicon loader (refuses truncated lists)
│   ├── uncertainty.py                      # tokenizer + negation-aware uncertainty counting
│   ├── qa_extract.py                       # Q&A boundary detection
│   ├── qa_isolation.py                     # executive-only answer attribution within the Q&A
│   ├── exec_roles.py                       # CEO/CFO/IR role attribution (roster + intro prose)
│   ├── features.py                         # forward EPS shift with quarter-gap guard
│   ├── insights.py                         # deterministic readouts: numbers → sentences
│   ├── rag/                                # grounded Q&A: chunking, hybrid index, answers
│   ├── price_drift.py                      # post-call return math (unit-tested)
│   └── universe.py                         # the universe rule — single edit point to change scope
├── tests/                                  # 71 unit tests
├── lm_uncertainty_terms.txt                # full 297-term LM uncertainty category
├── lm_negative_terms.txt                   # full 2,355-term LM negative category (tone control)
├── lm_positive_terms.txt                   # full 354-term LM positive category (tone control)
├── lm_litigious_terms.txt                  # full 904-term LM litigious category (tone control)
└── lm_constraining_terms.txt               # full 184-term LM constraining category (tone control)
```

## Quick Start

```bash
pip install -r requirements.txt
python -m pytest tests/            # 71 tests
python -m scripts.build_features   # rebuilds the parquet (downloads dataset on first run)
python -m scripts.analyze_uncertainty_growth
python -m scripts.latest_signals       # score each ticker's most recent call
python -m scripts.fetch_recent_signals # calibrated 2025Q2–2026 quarters (explorer)
python -m scripts.export_web_data      # render web/index.html (panel + recent, data inlined)
```

Score any text directly:

```python
from earnings_signals.lexicon import load_uncertainty_terms
from earnings_signals.uncertainty import count_uncertainty

lexicon = load_uncertainty_terms()
result = count_uncertainty(
    "We believe revenue could potentially exceed expectations, "
    "though there is no material risk to our guidance.",
    lexicon,
)
print(result.uncertainty_count, result.negation_excluded, result.density)
```

## Data Sources

- **Transcripts + EPS (validated panel, 2013–2025Q1):** [glopardo/sp500-earnings-transcripts](https://huggingface.co/datasets/glopardo/sp500-earnings-transcripts) (Hugging Face)
- **Recent transcripts (explorer signal + `/ask` retrieval index, through 2026):** [Rogersurf/earnings-call-transcripts](https://huggingface.co/datasets/Rogersurf/earnings-call-transcripts) (Hugging Face; Motley Fool scrapes)
- **Uncertainty Dictionary:** [Loughran-McDonald Master Dictionary](https://sraf.nd.edu/loughranmcdonald-master-dictionary/)

## Roadmap

- [x] Q&A isolation recovery — operator analyst-handoff fallback (95.8% → 98.4%)
- [x] LM tone controls — negative, litigious, constraining (uncertainty survives all three)
- [x] Executive-only scoring — analyst questions stripped from the signal (98% attribution)
- [x] CEO/CFO role split — roster + intro-prose attribution, validated across the 2018/2019 format change; CEO hedging is the carrier
- [x] Full S&P 500 primary panel — all 11 GICS sectors, sector heterogeneity as an analysis dimension
- [x] Price-based outcomes scaffolded — post-call drift fetch (FMP **or** Alpha Vantage) + regression + CI workflow (activate with an `FMP_API_KEY` or `ALPHAVANTAGE_API_KEY` secret)
- [x] Grounded Q&A over the corpus — hybrid retrieval (BM25 + dense, RRF), verbatim cited answers, measured recall@K, calibrated refusal
- [ ] Intent router in front of `/ask` — classify in-scope vs out-of-scope questions before retrieval (the refusal threshold catches gibberish; lexically-overlapping off-topic questions need a router)

## License

MIT License

## Author

**Ahdithan Uthayakumar**
[LinkedIn](https://linkedin.com/in/ahdithan) · [GitHub](https://github.com/ahdithanu)
