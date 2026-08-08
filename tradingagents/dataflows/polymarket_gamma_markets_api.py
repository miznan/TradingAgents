"""Gamma markets-listing client for the wallet-tracking pipeline's market inventory.

Deliberately NOT registered in ``VENDOR_METHODS`` — same reasoning as
``polymarket_data_api.py``: this returns structured dicts for a deterministic
batch job, not markdown for an LLM prompt.

Uses the ``/markets/keyset`` endpoint, not the classic ``/markets`` endpoint:
the classic endpoint's ``offset`` pagination errors out past ~2000 rows
("offset too large, use /markets/keyset for deeper pagination" — verified
directly against the live API on 2026-08-08). Keyset pagination has no such
limit and, critically, supports ``order=closedTime``, which is the only way
to page through resolved markets anchored on actual resolution time rather
than the unreliable scheduled ``endDate`` (also verified directly: a batch
of markets scheduled to end in Feb 2026 didn't actually close until
Apr-Aug 2026 -- ``endDate`` is not a resolution-date proxy).
"""

from __future__ import annotations

import logging

import requests

from .errors import VendorError, VendorRateLimitError

logger = logging.getLogger(__name__)

GAMMA_BASE = "https://gamma-api.polymarket.com"

REQUEST_TIMEOUT = 30

MARKETS_PAGE_SIZE = 100


def fetch_markets_page(
    closed: bool = True,
    order: str = "closedTime",
    ascending: bool = False,
    limit: int = MARKETS_PAGE_SIZE,
    after_cursor: str | None = None,
) -> dict:
    """One page of ``/markets/keyset``.

    Returns ``{"markets": [...], "next_cursor": str | None}``.
    """
    params = {
        "closed": str(closed).lower(),
        "order": order,
        "ascending": str(ascending).lower(),
        "limit": limit,
    }
    if after_cursor:
        params["after_cursor"] = after_cursor

    response = requests.get(f"{GAMMA_BASE}/markets/keyset", params=params, timeout=REQUEST_TIMEOUT)
    if response.status_code == 429:
        raise VendorRateLimitError("Polymarket Gamma API rate-limited /markets/keyset")
    try:
        response.raise_for_status()
    except requests.HTTPError as e:
        raise VendorError(f"Polymarket Gamma API /markets/keyset failed: {e}") from e

    body = response.json()
    if "error" in body:
        raise VendorError(f"Polymarket Gamma API /markets/keyset error: {body['error']}")
    return {"markets": body.get("markets", []), "next_cursor": body.get("next_cursor")}
