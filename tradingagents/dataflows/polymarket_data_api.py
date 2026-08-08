"""Polymarket Data API client for the wallet-tracking pipeline.

Deliberately NOT registered in ``VENDOR_METHODS`` (dataflows/interface.py).
That registry's contract is "vendor returns a markdown string for an LLM
prompt" (see ``route_to_vendor``); this module returns structured dicts for
a deterministic ETL job, which is a different contract entirely. Import and
call it directly; mock it directly in tests. Revisit registering it only if
a wallet-tracking *agent* is added to the graph (out of scope for now).

Uses Polymarket's public Data API (https://data-api.polymarket.com) — no
key, no auth. Endpoints and limits verified against live docs on 2026-08-08:
https://docs.polymarket.com/api-reference/core/get-trades-for-a-user-or-markets
https://docs.polymarket.com/api-reference/rate-limits
"""

from __future__ import annotations

import logging

import requests

from .errors import VendorError, VendorRateLimitError

logger = logging.getLogger(__name__)

DATA_API_BASE = "https://data-api.polymarket.com"

REQUEST_TIMEOUT = 30

# Per Polymarket's documented /trades limits: page size clamps at 10000 but
# rate limiting (200 req/10s) makes small pages the practical choice; offset
# is rejected outright past this cap within a single start/end window.
TRADES_PAGE_SIZE = 500
TRADES_OFFSET_CAP = 10000


def fetch_trades(
    start: int, end: int, limit: int = TRADES_PAGE_SIZE, offset: int = 0, market: str | None = None
) -> list[dict]:
    """Fetch one page of trades in the ``[start, end)`` epoch-second window.

    ``takerOnly=false`` is passed explicitly: the API defaults to
    ``takerOnly=true``, which would silently drop every maker-side fill and
    undercount market-maker wallets in the leaderboard.

    ``market``, when set, scopes to a single condition ID (or comma-separated
    list, per the API) instead of every trade platform-wide in the window --
    this is how a market-selected ingestion (vs. a raw calendar backfill)
    stays scoped to the markets actually chosen, via ``functools.partial``
    binding this kwarg per market rather than a signature change to the
    generic window-bisection logic in ``ingest_trades.py``.
    """
    params = {
        "start": start,
        "end": end,
        "limit": limit,
        "offset": offset,
        "takerOnly": "false",
    }
    if market:
        params["market"] = market
    response = requests.get(f"{DATA_API_BASE}/trades", params=params, timeout=REQUEST_TIMEOUT)
    if response.status_code == 429:
        raise VendorRateLimitError(f"Polymarket Data API rate-limited /trades (offset={offset})")
    try:
        response.raise_for_status()
    except requests.HTTPError as e:
        raise VendorError(f"Polymarket Data API /trades failed: {e}") from e
    return response.json()
