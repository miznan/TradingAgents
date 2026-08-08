"""Shared exponential-backoff retry for the Polymarket vendor clients.

Extracted after a live 408 timeout hit ``ingest_trades.py`` mid-run with no
retry at all -- ``market_inventory.py`` already had this pattern for its own
transient-failure handling; sharing it once instead of drifting two copies.
"""

from __future__ import annotations

import logging
import time

from .errors import VendorError

logger = logging.getLogger(__name__)

MAX_RETRIES = 6
BACKOFF_BASE_SECONDS = 2
BACKOFF_MAX_SECONDS = 60


def fetch_with_retry(fetch_fn, sleep_fn=time.sleep, max_retries: int = MAX_RETRIES, **kwargs):
    """Call ``fetch_fn(**kwargs)``, retrying ``VendorError`` with exponential backoff."""
    attempt = 0
    while True:
        try:
            return fetch_fn(**kwargs)
        except VendorError as e:
            attempt += 1
            if attempt > max_retries:
                raise
            delay = min(BACKOFF_BASE_SECONDS * (2 ** (attempt - 1)), BACKOFF_MAX_SECONDS)
            logger.warning(
                "fetch failed (attempt %d/%d), retrying in %ds: %s",
                attempt, max_retries, delay, e,
            )
            sleep_fn(delay)
