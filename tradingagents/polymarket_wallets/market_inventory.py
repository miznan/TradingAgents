"""Crawl Gamma for every market resolved within a time window (metadata only).

Pages ``/markets/keyset?closed=true&order=closedTime&ascending=false`` from
now backwards. Because the API returns pages in strictly descending
``closedTime`` order, the crawl can stop the moment it sees a market whose
``closedTime`` falls before the requested cutoff -- everything after that
point, on this page and every subsequent one, is guaranteed older. No
end_date filtering, no offset pagination, no per-week bucketing: one
continuous cursor walk gives an exact, complete result.

This module does not classify resolution outcomes (see resolve_outcomes.py)
or touch trades -- it only populates ``polymarket_markets`` metadata columns,
leaving ``resolution_status`` at its default ``UNRESOLVED`` for every row.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Protocol

from tradingagents.dataflows.polymarket_gamma_markets_api import (
    MARKETS_PAGE_SIZE,
    fetch_markets_page,
)
from tradingagents.dataflows.retry import fetch_with_retry

logger = logging.getLogger(__name__)


class MarketStore(Protocol):
    def upsert_markets(self, rows: list[dict]) -> None: ...


def _parse_closed_time(market: dict) -> datetime | None:
    raw = market.get("closedTime")
    if not raw:
        return None
    # Gamma renders this as "2026-08-07 23:55:57+00" (space, not "T").
    normalized = raw.replace(" ", "T", 1) if " " in raw and "T" not in raw else raw
    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        return None


def to_row(market: dict) -> dict:
    """Map a raw Gamma market object to a ``polymarket_markets`` row."""
    events = market.get("events") or []
    return {
        "condition_id": market.get("conditionId"),
        "gamma_id": market.get("id"),
        "question": market.get("question") or "",
        "slug": market.get("slug"),
        "event_slug": events[0].get("slug") if events else None,
        "category": market.get("category"),
        "created_at": market.get("createdAt"),
        "end_date": market.get("endDate"),
        "closed_time": market.get("closedTime"),
        "closed": bool(market.get("closed")),
        "volume_num": market.get("volumeNum"),
        "liquidity_num": market.get("liquidityNum"),
        "uma_resolution_status_raw": market.get("umaResolutionStatus"),
        "outcome_prices_raw": market.get("outcomePrices"),
        "outcomes_raw": market.get("outcomes"),
    }


def crawl_resolved_markets(
    store: MarketStore,
    cutoff: datetime,
    fetch_fn=fetch_markets_page,
    page_size: int = MARKETS_PAGE_SIZE,
    sleep_fn=time.sleep,
) -> int:
    """Upsert every market whose ``closedTime`` is >= ``cutoff``.

    Returns the number of markets upserted. Transient fetch failures (rate
    limits, 5xx) are retried with exponential backoff up to ``MAX_RETRIES``;
    exhausting retries propagates the error rather than silently truncating
    the walk.
    """
    total = 0
    cursor = None
    while True:
        page = fetch_with_retry(
            fetch_fn, sleep_fn=sleep_fn,
            closed=True, order="closedTime", ascending=False, limit=page_size, after_cursor=cursor,
        )
        markets = page["markets"]
        if not markets:
            return total

        keep = []
        crossed_cutoff = False
        for market in markets:
            closed_time = _parse_closed_time(market)
            if closed_time is None or closed_time < cutoff:
                crossed_cutoff = True
                break
            keep.append(market)

        if keep:
            store.upsert_markets([to_row(m) for m in keep])
            total += len(keep)

        if crossed_cutoff:
            return total

        cursor = page["next_cursor"]
        if not cursor:
            return total
