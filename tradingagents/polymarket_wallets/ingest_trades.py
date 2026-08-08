"""Backfill Polymarket trades into Postgres.

Cursor design
-------------
The Data API's ``/trades`` endpoint has no cursor token: pagination is
``offset``-based within a ``start``/``end`` epoch-second window, and offset is
capped at ``TRADES_OFFSET_CAP`` (10000) per window — a busy window (e.g. an
election night) can contain more trades than that cap allows to page through.
``start``/``end`` are inclusive on BOTH ends -- verified directly against the
live API (a ``[t-1, t]`` window and a ``[t, t+1]`` window both return every
trade timestamped exactly ``t``), not the half-open ``[start, end)`` this
module assumed for its first working version. That assumption produced a
real, silent ~3x duplication in a live ingestion run before it was caught:
every bisection re-fetched the boundary second's trades in both children,
compounding at every recursion level for busy markets. Bisection children
are ``[start, mid]`` and ``[mid + 1, end]`` -- see ``commit_bisection``.

Rather than truncate busy periods, a window that is about to hit the cap is
*bisected* into two halves at its temporal midpoint, and each half re-enters
the work queue as its own window. A window is only ever marked ``done`` when
a fetch returns fewer than a full page — i.e. it is verified exhausted
strictly under the cap. Windows are append-only (bisection inserts new rows
rather than mutating the parent), so the queue is a full audit trail of what
has and hasn't been fetched.

Idempotency key
----------------
A single transaction can sweep the order book, producing several fills with
identical (tx, wallet, asset, side, timestamp) but different price/size —
those are distinct real trades and are distinguished naturally by including
price and size in the key. The residual case is two fills identical across
*every* field (same tx, wallet, asset, side, price, size, timestamp) —
genuinely simultaneous dust-sized fills. ``dup_ordinal`` disambiguates those:
"how many rows with this exact natural key are already committed to the DB,
plus this row's position among same-key rows within the current page."

Why that's safe (and an earlier batch-local-only design wasn't)
-----------------------------------------------------------------
A DB-count-based ordinal is the obvious approach, but it has a sharp edge: if
a page's rows are upserted and *then* the cursor (``next_offset``) advance is
persisted as two separate writes, a crash in between leaves the rows
committed but the cursor pointing at the same offset. Resuming re-fetches
that exact page, the DB-count query now sees its own prior insert as
"already existing", and assigns the retry higher ordinals than before —
inserting phantom duplicate rows. An earlier version of this module used a
batch-local-only ordinal (ignoring DB state entirely) specifically to dodge
that bug, but that traded it for a worse one: two genuinely-duplicate fills
of the same tx that happen to straddle a page boundary each get numbered
ordinal 0 in their own page and collide on upsert, silently dropping one —
not a rare, contained edge case, but exactly the kind of case a wallet's
edge score should never silently lose a row over.

The actual fix is atomicity, not a weaker ordinal scheme: every page's
upsert and its cursor advance (or terminal state change) commit together in
one transaction via ``TradeWindowStore.commit_page``/``commit_bisection``.
That removes the half-committed state the batch-local design was working
around, so DB-count-based ordinals — which naturally carry over correctly
across a page boundary — are safe again. See ``TestCrossPageDuplicates`` in
the test suite for the scenario this fixes.

Non-overlap invariant
----------------------
``existing_counts_for_tx`` looks at the *whole* ``polymarket_trades`` table
for a tx hash, not just the current window — which means two *overlapping*
windows for the same scope would double-count every row they share (an
ordinary, non-duplicate row inserted by window A gets seeded as "already
exists" when window B reprocesses the same natural key, and is assigned a
new ordinal instead of hitting ``ON CONFLICT``). This is safe only because
every window this module creates is guaranteed non-overlapping: the single
seed window, and every bisection child ``[start, mid)``/``[mid, end)``,
partition their parent range exactly. Nothing in this module ever creates or
re-dispatches an overlapping or already-``done`` window — do not add a way
to manually reset a window's status back to ``pending`` without also
solving this, or a re-run will duplicate every ordinary row it touches.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Protocol

from tradingagents.dataflows.polymarket_data_api import (
    TRADES_OFFSET_CAP,
    TRADES_PAGE_SIZE,
    fetch_trades,
)
from tradingagents.dataflows.retry import fetch_with_retry

logger = logging.getLogger(__name__)

# Below this width a window can no longer be halved usefully. Hitting this is
# a real anomaly (>10000 trades in under a second) worth failing loudly on
# rather than silently truncating.
MIN_WINDOW_SECONDS = 1


class IngestError(Exception):
    """Raised when a window cannot be processed without losing data."""


@dataclass
class IngestWindow:
    id: int
    scope: str
    window_start: int
    window_end: int
    next_offset: int = 0


class TradeWindowStore(Protocol):
    """Storage contract ``process_window``/``run_backfill`` depend on.

    Kept as a narrow Protocol (not the concrete Postgres class) so the
    orchestration logic is unit-testable against a plain in-memory fake,
    with no database required. ``commit_page``/``commit_bisection`` are the
    only write paths and both are required to be atomic (see module
    docstring) — that's the contract a real implementation must honor, not
    something ``process_window`` can enforce from the outside.
    """

    def claim_next_window(self, scope: str) -> IngestWindow | None: ...
    def mark_failed(self, window: IngestWindow, error: str) -> None: ...
    def enqueue(self, scope: str, window_start: int, window_end: int) -> None: ...
    def has_windows(self, scope: str) -> bool: ...
    def existing_counts_for_tx(self, tx_hashes: list[str]) -> dict[tuple, int]: ...

    def commit_page(self, window: IngestWindow, rows: list[dict], next_offset: int | None) -> None:
        """Atomically upsert ``rows`` and advance the cursor.

        ``next_offset=None`` means the window is genuinely exhausted (last
        page was short) — commit the rows and mark the window ``done`` in
        the same transaction. Otherwise persist ``rows`` and the new
        ``next_offset`` together.
        """
        ...

    def commit_bisection(self, window: IngestWindow, rows: list[dict], mid: int) -> None:
        """Atomically upsert the page that hit the cap, mark this window
        superseded, and enqueue its two [start, mid) / [mid, end) children.
        """
        ...


def _natural_key(row: dict) -> tuple:
    """The dedup key minus ``dup_ordinal`` — see module docstring."""
    return (
        row["transactionHash"],
        row["proxyWallet"],
        row["asset"],
        row["side"],
        str(row["price"]),
        str(row["size"]),
        int(row["timestamp"]),
    )


def assign_ordinals(rows: list[dict], existing_counts: dict[tuple, int]) -> list[dict]:
    """Attach ``dup_ordinal`` to each row.

    Pure function: no I/O. ``existing_counts`` maps a natural key to how many
    rows with that key are already committed to the DB (from earlier, fully
    committed pages — never from the page currently in flight, since a page
    is only ever queried once per offset thanks to atomic commits). A local
    tally on top of that seed handles multiple same-key rows within this one
    batch.
    """
    counts = dict(existing_counts)
    out = []
    for row in rows:
        key = _natural_key(row)
        ordinal = counts.get(key, 0)
        counts[key] = ordinal + 1
        out.append({**row, "dup_ordinal": ordinal})
    return out


def bisect_midpoint(start: int, end: int) -> int:
    return start + (end - start) // 2


def process_window(
    store: TradeWindowStore,
    window: IngestWindow,
    fetch_fn=fetch_trades,
    page_size: int = TRADES_PAGE_SIZE,
    offset_cap: int = TRADES_OFFSET_CAP,
    sleep_fn=time.sleep,
) -> None:
    """Page through one window until it's exhausted, bisected, or failed.

    Transient fetch failures (rate limits, 5xx, timeouts) are retried with
    exponential backoff (see ``dataflows/retry.py``) -- a live 408 on the
    very first market of a real ingestion run hit this with zero retry
    before the fix, killing the whole run over one flaky request.
    """
    while True:
        try:
            page = fetch_with_retry(
                fetch_fn, sleep_fn=sleep_fn,
                start=window.window_start,
                end=window.window_end,
                limit=page_size,
                offset=window.next_offset,
            )
        except Exception as e:  # noqa: BLE001 - convert to a stored failure
            store.mark_failed(window, str(e))
            raise IngestError(f"window {window.id} failed: {e}") from e

        tx_hashes = list({row["transactionHash"] for row in page})
        existing_counts = store.existing_counts_for_tx(tx_hashes) if tx_hashes else {}
        rows = assign_ordinals(page, existing_counts)

        if len(page) < page_size:
            # Genuinely exhausted strictly under the cap.
            store.commit_page(window, rows, next_offset=None)
            return

        next_offset = window.next_offset + page_size
        if next_offset + page_size > offset_cap:
            # Continuing risks crossing the cap on the *next* fetch: bisect
            # now, before any page is skipped. Never advance past the cap.
            # This page's rows still get committed — a bisection must not
            # drop data that was already successfully fetched.
            width = window.window_end - window.window_start
            if width < 2 * MIN_WINDOW_SECONDS:
                store.mark_failed(
                    window,
                    f"offset cap hit with window already at minimum width "
                    f"({width}s) — cannot bisect further",
                )
                raise IngestError(
                    f"window {window.id} ({window.window_start}-{window.window_end}) "
                    f"exceeds the offset cap even at {width}s resolution"
                )
            mid = bisect_midpoint(window.window_start, window.window_end)
            store.commit_bisection(window, rows, mid)
            return

        store.commit_page(window, rows, next_offset=next_offset)
        window.next_offset = next_offset


def seed_backfill(store: TradeWindowStore, scope: str, start: int, end: int) -> None:
    """Enqueue the initial window for a scope, unless one already exists.

    Safe to call repeatedly (e.g. on every process start) — it's a no-op
    once the scope has any window row, so it never re-seeds over an
    in-progress or completed backfill.
    """
    if not store.has_windows(scope):
        store.enqueue(scope, start, end)


def run_backfill(
    store: TradeWindowStore,
    scope: str,
    fetch_fn=fetch_trades,
    page_size: int = TRADES_PAGE_SIZE,
    offset_cap: int = TRADES_OFFSET_CAP,
    sleep_fn=time.sleep,
) -> int:
    """Process every pending/resumable window for ``scope`` until none remain.

    Returns the number of windows processed (including ones later superseded
    by bisection — those still count as one unit of work done).
    """
    processed = 0
    while True:
        window = store.claim_next_window(scope)
        if window is None:
            return processed
        process_window(store, window, fetch_fn=fetch_fn, page_size=page_size, offset_cap=offset_cap, sleep_fn=sleep_fn)
        processed += 1
