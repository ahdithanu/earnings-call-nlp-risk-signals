# Security

## Reporting a vulnerability

Open a [private security advisory](../../security/advisories/new) on this
repository, or contact the maintainer directly. Please do not open a
public issue for an exploitable problem. You should get a response within
a few days; fixes for confirmed issues in the API service are prioritized
over everything else.

## Threat model (what this service is and is not)

The API (`earnings_signals/api.py`) is a read-only analytics service over
public earnings-call transcripts. It stores no user data, has no database,
and executes nothing from its inputs — `/score` and `/ask` run
deterministic lexicon counting and retrieval over caller-supplied text.
The main risks are therefore abuse (resource exhaustion, scraping) and
supply chain, not data breach.

## Controls in place

**Authentication (opt-in).** Set `API_KEYS` (comma-separated) and every
POST endpoint requires a matching `X-API-Key` header; comparison is
constant-time (`hmac.compare_digest`). Unset, the service runs in open
demo mode. GET endpoints (watchlist, insights, health) serve public
artifacts and are never gated. Keys are deployment configuration
(environment variable / secrets manager), never committed.

**Rate limiting.** `RATE_LIMIT_PER_MINUTE` (default 30, `0` disables)
enforces a sliding 60-second window per client IP on POST endpoints,
returning 429 with `Retry-After`. *Known limitation:* the window is in
process memory — correct for a single instance, but each replica behind a
load balancer enforces its own budget. Multi-instance deployments need a
shared store (e.g. Redis) or an edge limiter (API gateway / WAF); this is
deliberate scope, not an oversight.

**Input bounds.** `/score` rejects bodies over 1 MB (413); request models
are strictly typed via pydantic.

**Logging.** One structured JSON line per request (method, path, status,
duration, client IP). Request/response bodies and query strings are never
logged — caller text must not leak into log pipelines. API keys are never
logged.

**Prompt injection.** The `/ask` pipeline is layered against it: an
intent router refuses out-of-scope/instruction-override questions before
any retrieval; the generative mode is constrained to retrieved excerpts
with a grounding check that falls back to extractive quotes; the default
extractive mode contains no LLM at all. See `docs/AGENT_DESIGN.md`.

**Client IP trust.** The limiter and logs use the socket peer address.
Behind a reverse proxy, run uvicorn with `--proxy-headers
--forwarded-allow-ips=<proxy>` so the real client IP is restored by the
server rather than trusted from a spoofable `X-Forwarded-For` here.

**CORS.** Open (`*`) by design for the demo; a production deployment
gating POSTs with keys should also narrow `allow_origins` in
`earnings_signals/api.py`.

## Supply chain

- `.github/workflows/security.yml` runs `pip-audit` against the resolved
  environment and CodeQL static analysis on every push/PR and weekly.
- `.github/dependabot.yml` keeps Python dependencies and GitHub Actions
  current with weekly grouped PRs.
- CI installs from `pyproject.toml` ranges; there is no cross-platform
  lockfile (the sandbox and CI run different Python builds), which is why
  the audit runs against what CI actually resolves.

## Repository settings (maintainer checklist, not enforceable from code)

- Enable GitHub secret scanning + push protection (Settings → Code
  security).
- Branch protection on `main` (require CI green before merge).
- Secrets (`ALPHAVANTAGE_API_KEY`, `ANTHROPIC_API_KEY`, deploy role ARNs)
  live only in Actions secrets / the deployment environment; they are
  never committed and never pasted into issues or chat.
