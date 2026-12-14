"""Shared test configuration.

Rate limiting defaults to off for the suite: the in-memory sliding
window is per-process, so the API tests' POSTs would otherwise share one
budget and trip 429s depending on test order. tests/test_hardening.py
re-enables it explicitly per test.
"""

import os

os.environ.setdefault("RATE_LIMIT_PER_MINUTE", "0")
