# Scoring API image. The lexicon .txt files and results/ watchlist live at
# the repo root (referenced relative to the package), so the image copies
# the project rather than installing from a wheel.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# Install deps first for layer caching: metadata + package only.
COPY pyproject.toml README.md ./
COPY earnings_signals ./earnings_signals
RUN pip install ".[api,rag,llm]"

# Bake the embedding model into the image (~30MB) so /ask needs no network
# or model download at runtime; world-readable for the non-root user.
RUN python -c "from model2vec import StaticModel; StaticModel.from_pretrained('minishlab/potion-base-8M')" \
    && chmod -R a+rX /opt/hf-cache

# Data the service reads at runtime. data/processed is filtered by
# .dockerignore to the insights artifact plus — when fetched before the
# build (scripts/fetch_rag_index.py) — the retrieval index behind /ask;
# without the index the image still builds and /ask returns 503.
COPY lm_uncertainty_terms.txt lm_negative_terms.txt lm_positive_terms.txt \
     lm_litigious_terms.txt lm_constraining_terms.txt ./
COPY results/latest_uncertainty_signals.csv ./results/latest_uncertainty_signals.csv
COPY data/processed ./data/processed

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz', timeout=2)"

# --no-proxy-headers: client identity is decided in ONE place
# (earnings_signals/hardening.py, TRUST_PROXY_FORWARDED) instead of
# uvicorn conditionally rewriting it from spoofable headers.
CMD ["uvicorn", "earnings_signals.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
