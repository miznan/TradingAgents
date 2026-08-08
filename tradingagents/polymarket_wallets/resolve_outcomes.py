"""Classify stored markets into a resolution_status, from data already on hand.

Deliberately makes no network calls: ``market_inventory.py`` already stored
``closed``, ``uma_resolution_status_raw``, and ``outcome_prices_raw`` for
every market it crawled, so classification is a pure read-transform-write
pass over the DB. Re-running this later (once trades exist and resolution
lags them by weeks-to-months, per the original design constraint) just
reclassifies whatever has changed since the last market_inventory crawl --
no re-fetch needed for that either, as long as the crawl itself is re-run
periodically to refresh ``closed``/``outcome_prices_raw`` on previously-
unresolved markets.

Classification rules
---------------------
- Not closed                                        -> UNRESOLVED
- Closed, UMA status == "proposed"                   -> UMA_PROPOSED (still inside the
                                                          challenge window -- NOT a final
                                                          outcome, must be excluded from
                                                          edge same as UNRESOLVED)
- Closed, UMA status == "disputed"                   -> DISPUTED
- Closed, no parseable outcome prices                -> INVALID
- Closed, exactly two outcomes both ~0.5              -> SPLIT (voided as ambiguous)
- Closed, exactly one outcome price ~1.0 (rest ~0.0)  -> RESOLVED_YES/RESOLVED_NO (binary)
                                                          or RESOLVED_YES (categorical, >2
                                                          outcomes -- see winning_outcome_index
                                                          for which one actually won)
- Anything else (zero winners, multiple winners,
  malformed/non-summing prices)                       -> INVALID

Verified against live examples, not assumed: a pre-UMA market with
``outcomePrices: ["0", "0"]`` (neither side settled) is real and exactly
what INVALID exists to catch rather than silently coerce. Likewise 95 real
markets out of a 397K sample were ``closed=true`` with ``outcomePrices``
already showing a clean winner but ``umaResolutionStatus="proposed"`` --
i.e. still inside UMA's dispute-challenge window. Treating those as final
(the pre-UMA_PROPOSED behavior) would silently score outcomes that can
still flip.
"""

from __future__ import annotations

import json
import logging
from typing import Protocol

logger = logging.getLogger(__name__)

WINNER_EPSILON = 0.02
SPLIT_EPSILON = 0.05
SPLIT_CENTER = 0.5


def _parse_prices(outcome_prices_raw) -> list[float] | None:
    if outcome_prices_raw is None:
        return None
    if isinstance(outcome_prices_raw, str):
        try:
            outcome_prices_raw = json.loads(outcome_prices_raw)
        except (json.JSONDecodeError, TypeError):
            return None
    if not isinstance(outcome_prices_raw, list) or not outcome_prices_raw:
        return None
    try:
        return [float(p) for p in outcome_prices_raw]
    except (TypeError, ValueError):
        return None


def classify_resolution(
    closed: bool,
    uma_resolution_status_raw: str | None,
    outcome_prices_raw,
) -> tuple[str, int | None]:
    """Pure classifier. Returns ``(resolution_status, winning_outcome_index)``."""
    if not closed:
        return "UNRESOLVED", None

    uma_status = (uma_resolution_status_raw or "").lower()
    if uma_status == "disputed":
        return "DISPUTED", None
    if uma_status == "proposed":
        return "UMA_PROPOSED", None

    prices = _parse_prices(outcome_prices_raw)
    if prices is None:
        return "INVALID", None

    if len(prices) == 2 and all(abs(p - SPLIT_CENTER) < SPLIT_EPSILON for p in prices):
        return "SPLIT", None

    winners = [i for i, p in enumerate(prices) if abs(p - 1.0) < WINNER_EPSILON]
    if len(winners) != 1:
        return "INVALID", None

    idx = winners[0]
    if len(prices) == 2:
        return ("RESOLVED_YES" if idx == 0 else "RESOLVED_NO"), idx
    # Categorical (>2 outcomes): one clean winner exists, but the YES/NO
    # names don't apply -- RESOLVED_YES is used as "resolved cleanly to one
    # outcome"; winning_outcome_index carries which outcome actually won.
    return "RESOLVED_YES", idx


class MarketClassificationStore(Protocol):
    def iter_unclassified(self, batch_size: int) -> list[dict]: ...
    def apply_classifications(self, updates: list[tuple[str, str, int | None]]) -> None: ...


def resolve_pending(store: MarketClassificationStore, batch_size: int = 5000) -> int:
    """Classify every market not yet classified. Returns the number updated."""
    total = 0
    while True:
        batch = store.iter_unclassified(batch_size)
        if not batch:
            return total
        updates = []
        for row in batch:
            status, winning_idx = classify_resolution(
                row["closed"], row["uma_resolution_status_raw"], row["outcome_prices_raw"]
            )
            updates.append((row["condition_id"], status, winning_idx))
        store.apply_classifications(updates)
        total += len(updates)
