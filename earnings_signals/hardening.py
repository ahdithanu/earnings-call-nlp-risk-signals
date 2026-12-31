"""Operational hardening for the API: auth, rate limiting, access logs.

Three concerns, one middleware, all opt-in by environment variable so
the open demo deployment keeps working unchanged:

  API_KEYS                comma-separated list of accepted keys. When
                          set, every POST endpoint (/score, /ask — the
                          ones that do work on caller-supplied input)
                          requires a matching ``X-API-Key`` header;
                          comparison is constant-time. When unset the
                          service stays in open demo mode. GET endpoints
                          (public artifacts: watchlist, insights,
                          health) are never gated.
  RATE_LIMIT_PER_MINUTE   sliding-window limit per client IP on POST
                          endpoints (default 30; 0 disables). The
                          window lives in process memory: correct for a
                          single instance, NOT shared across replicas —
                          behind a load balancer each replica enforces
                          its own budget (documented in SECURITY.md; a
                          shared store is the multi-instance answer).

Access logging writes one structured JSON line per request to the
``earnings_signals.access`` logger: method, path, status, duration,
client. Request and response BODIES are never logged — /score and /ask
carry caller text that must not end up in log pipelines; query strings
are dropped for the same reason. API keys are never logged.

Trust boundary note: the client IP is the socket peer. Behind a reverse
proxy run uvicorn with ``--proxy-headers --forwarded-allow-ips`` so the
peer is restored from X-Forwarded-For by the server, not trusted here
from a spoofable header.
"""

import hmac
import json
import logging
import os
import threading
import time
from collections import deque

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

logger = logging.getLogger("earnings_signals.access")

_WINDOW_SECONDS = 60.0
DEFAULT_RATE_LIMIT = 30
# Reject POST bodies above this size BEFORE they are buffered and parsed —
# the per-endpoint checks (e.g. /score's 1MB text cap) run after parsing,
# which is too late for memory. 2MB fits every legitimate request (one
# transcript is ~50KB) with an order of magnitude to spare.
DEFAULT_MAX_BODY_BYTES = 2_000_000


def _max_body_bytes() -> int:
    try:
        return int(os.environ.get("MAX_BODY_BYTES", str(DEFAULT_MAX_BODY_BYTES)))
    except ValueError:
        return DEFAULT_MAX_BODY_BYTES


def client_key(request: Request) -> str:
    """The identity the rate limiter buckets on.

    Direct exposure (default): the socket peer, and the X-Forwarded-For
    header is deliberately ignored — any client can write that header.

    Behind a trusted reverse proxy (Render, App Runner...), set
    TRUST_PROXY_FORWARDED=1: the nearest proxy APPENDS the real client to
    X-Forwarded-For, so the RIGHTMOST entry is proxy-written truth and
    anything an attacker prepends sits to its left, ignored. Without this,
    every caller behind the proxy shares the proxy's own IP — one bucket
    for the whole world.
    """
    if os.environ.get("TRUST_PROXY_FORWARDED") == "1":
        xff = request.headers.get("x-forwarded-for", "")
        if xff:
            return xff.rsplit(",", 1)[-1].strip()
    return request.client.host if request.client else "unknown"


def _configured_keys() -> list[str]:
    raw = os.environ.get("API_KEYS", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


def _key_ok(presented: str | None, keys: list[str]) -> bool:
    if not presented:
        return False
    # Compare against every key so timing doesn't reveal which one matched.
    ok = False
    for k in keys:
        if hmac.compare_digest(presented, k):
            ok = True
    return ok


def _rate_limit() -> int:
    try:
        return int(os.environ.get("RATE_LIMIT_PER_MINUTE", str(DEFAULT_RATE_LIMIT)))
    except ValueError:
        return DEFAULT_RATE_LIMIT


class SlidingWindowLimiter:
    """Per-key sliding 60s window, in process memory (single-instance)."""

    def __init__(self) -> None:
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, now: float | None = None) -> float | None:
        """None if allowed (and records the hit), else seconds to wait."""
        if limit <= 0:
            return None
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= _WINDOW_SECONDS:
                q.popleft()
            if len(q) >= limit:
                return _WINDOW_SECONDS - (now - q[0])
            q.append(now)
            # Opportunistic cleanup so one-off clients don't accumulate.
            if len(self._hits) > 10_000:
                for k in [k for k, v in self._hits.items() if not v]:
                    del self._hits[k]
            return None


def install(app: FastAPI) -> None:
    """Attach auth + rate-limit + access-log middleware to the app.

    Env is read per request (not at import) so configuration — and
    tests — can change it without rebuilding the app.
    """
    limiter = SlidingWindowLimiter()

    @app.middleware("http")
    async def _guard(request: Request, call_next) -> Response:
        start = time.perf_counter()
        client = client_key(request)
        response: Response | None = None

        if request.method == "POST":
            keys = _configured_keys()
            content_length = request.headers.get("content-length")
            if keys and not _key_ok(request.headers.get("x-api-key"), keys):
                response = JSONResponse({"detail": "missing or invalid X-API-Key"}, status_code=401)
            elif content_length is None:
                # No Content-Length means the body size is unknowable before
                # reading it; every legitimate client of this API sends one.
                response = JSONResponse({"detail": "Content-Length required"}, status_code=411)
            elif not content_length.isdigit() or int(content_length) > _max_body_bytes():
                response = JSONResponse(
                    {"detail": f"request body exceeds {_max_body_bytes()} bytes"},
                    status_code=413,
                )
            else:
                wait = limiter.check(client, _rate_limit())
                if wait is not None:
                    response = JSONResponse(
                        {"detail": "rate limit exceeded; retry later"},
                        status_code=429,
                        headers={"Retry-After": str(int(wait) + 1)},
                    )

        if response is None:
            response = await call_next(request)

        logger.info(
            json.dumps(
                {
                    "method": request.method,
                    "path": request.url.path,  # no query string, no body
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - start) * 1000, 1),
                    "client": client,
                }
            )
        )
        return response
