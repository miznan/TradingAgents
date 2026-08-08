"""Unit tests for the wallet-tracking ingestion pipeline (polymarket_wallets/ingest_trades.py).

All tests run against ``FakeStore``, an in-memory stand-in for
``TradeWindowStore`` — no Postgres required. This mirrors the repo's existing
convention of mocking all network/external-service calls in unit tests. A
single ``@pytest.mark.integration`` test at the bottom exercises the real
``PostgresTradeWindowStore`` and is skipped unless ``POLYMARKET_TEST_DB_URL``
is set, consistent with the "integration: tests requiring external services"
marker already used elsewhere in this repo.
"""

import os

import pytest

from tradingagents.dataflows.errors import VendorError
from tradingagents.polymarket_wallets.ingest_trades import (
    IngestError,
    IngestWindow,
    _natural_key,
    assign_ordinals,
    bisect_midpoint,
    process_window,
    run_backfill,
    seed_backfill,
)


class FakeStore:
    """In-memory ``TradeWindowStore`` for tests.

    ``commit_page``/``commit_bisection`` insert rows and change window state
    within one method call, mirroring the atomicity a real implementation is
    required to provide across two DB statements (see ingest_trades.py's
    module docstring) — there's nothing to "get wrong" in-memory, but the
    method boundary matches the real contract so tests exercise the same
    call shape production code does.
    """

    def __init__(self):
        self._windows: dict[int, dict] = {}
        self._next_id = 1
        self.trades: list[dict] = []
        self._trade_keys: set[tuple] = set()

    def has_windows(self, scope: str) -> bool:
        return any(w["window"].scope == scope for w in self._windows.values())

    def enqueue(self, scope: str, window_start: int, window_end: int) -> None:
        window = IngestWindow(id=self._next_id, scope=scope, window_start=window_start, window_end=window_end)
        self._windows[window.id] = {"window": window, "status": "pending", "error": None}
        self._next_id += 1

    def claim_next_window(self, scope: str):
        candidates = [
            w for w in self._windows.values()
            if w["window"].scope == scope and w["status"] in ("pending", "in_progress")
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda w: w["window"].window_start)
        chosen = candidates[0]
        chosen["status"] = "in_progress"
        return chosen["window"]

    def mark_failed(self, window: IngestWindow, error: str) -> None:
        self._windows[window.id]["status"] = "failed"
        self._windows[window.id]["error"] = error

    def existing_counts_for_tx(self, tx_hashes: list[str]) -> dict[tuple, int]:
        counts: dict[tuple, int] = {}
        for row in self.trades:
            if row["transactionHash"] not in tx_hashes:
                continue
            key = _natural_key(row)
            counts[key] = counts.get(key, 0) + 1
        return counts

    def _insert_rows(self, rows: list[dict]) -> None:
        for row in rows:
            full_key = (_natural_key(row), row["dup_ordinal"])
            if full_key in self._trade_keys:
                continue
            self._trade_keys.add(full_key)
            self.trades.append(row)

    def commit_page(self, window: IngestWindow, rows: list[dict], next_offset) -> None:
        self._insert_rows(rows)
        if next_offset is None:
            self._windows[window.id]["status"] = "done"
        else:
            self._windows[window.id]["window"] = IngestWindow(
                id=window.id, scope=window.scope, window_start=window.window_start,
                window_end=window.window_end, next_offset=next_offset,
            )

    def commit_bisection(self, window: IngestWindow, rows: list[dict], mid: int) -> None:
        self._insert_rows(rows)
        self._windows[window.id]["status"] = "superseded"
        # start/end are inclusive on both ends (verified against the live
        # API) -- +1 on the right child avoids re-fetching mid's trades twice.
        self.enqueue(window.scope, window.window_start, mid)
        self.enqueue(window.scope, mid + 1, window.window_end)

    def status_of(self, window_id: int) -> str:
        return self._windows[window_id]["status"]


def _row(tx="0x1", wallet="0xw", asset="a", side="BUY", price="0.5", size="10", ts=0):
    return {
        "transactionHash": tx,
        "proxyWallet": wallet,
        "asset": asset,
        "conditionId": "cond-1",
        "side": side,
        "price": price,
        "size": size,
        "timestamp": ts,
        "outcome": "Yes",
        "outcomeIndex": 0,
    }


@pytest.mark.unit
class TestAssignOrdinals:
    def test_distinct_rows_all_get_ordinal_zero(self):
        rows = [_row(price="0.5"), _row(price="0.6")]

        result = assign_ordinals(rows, existing_counts={})

        assert [r["dup_ordinal"] for r in result] == [0, 0]

    def test_exact_duplicates_in_same_batch_get_incrementing_ordinals(self):
        rows = [_row(), _row(), _row()]  # identical on every natural-key field

        result = assign_ordinals(rows, existing_counts={})

        assert [r["dup_ordinal"] for r in result] == [0, 1, 2]

    def test_seeds_from_existing_db_counts(self):
        rows = [_row()]
        existing = {_natural_key(_row()): 2}

        result = assign_ordinals(rows, existing_counts=existing)

        assert result[0]["dup_ordinal"] == 2


@pytest.mark.unit
class TestBisectMidpoint:
    def test_splits_evenly(self):
        assert bisect_midpoint(0, 100) == 50

    def test_floors_odd_widths(self):
        assert bisect_midpoint(0, 101) == 50


@pytest.mark.unit
class TestProcessWindow:
    def test_short_page_marks_window_done(self):
        store = FakeStore()
        store.enqueue("trades", 0, 100)
        window = store.claim_next_window("trades")

        def fetch(start, end, limit, offset):
            return [_row(price=str(offset))]  # 1 row < page_size=2 -> exhausted

        process_window(store, window, fetch_fn=fetch, page_size=2, offset_cap=10)

        assert store.status_of(window.id) == "done"
        assert len(store.trades) == 1

    def test_hitting_offset_cap_bisects_instead_of_truncating(self):
        store = FakeStore()
        store.enqueue("trades", 0, 100)
        window = store.claim_next_window("trades")
        calls = []

        def fetch(start, end, limit, offset):
            calls.append(offset)
            return [_row(price=str(offset)), _row(price=str(offset + 1))]  # always full page

        process_window(store, window, fetch_fn=fetch, page_size=2, offset_cap=5)

        # Never issued a request whose offset+page_size would cross the cap.
        assert calls == [0, 2]
        assert store.status_of(window.id) == "superseded"
        # The page that triggered the cap still got its rows committed.
        assert len(store.trades) == 4

        children = [w for w in store._windows.values() if w["window"].id != window.id]
        assert len(children) == 2
        starts_ends = sorted((c["window"].window_start, c["window"].window_end) for c in children)
        # Non-overlapping: right child starts at mid+1, not mid.
        assert starts_ends == [(0, 50), (51, 100)]
        assert all(c["status"] == "pending" for c in children)

    def test_bisection_does_not_duplicate_trade_at_the_boundary_second(self):
        # Regression test for a real bug: the live API returns start/end
        # inclusive on BOTH ends, so a trade timestamped exactly at the
        # bisection midpoint would be returned by both children if the
        # right child's start were `mid` instead of `mid + 1`. Simulate
        # that inclusive-inclusive behavior here and prove no duplicate
        # lands in the store.
        store = FakeStore()
        store.enqueue("trades", 0, 100)
        window = store.claim_next_window("trades")
        boundary_row = _row(tx="0xboundary", price="0.5", ts=50)  # sits exactly at mid=50

        def fetch(start, end, limit, offset):
            # Only the original parent window (the full [0, 100] range) gets
            # the cap-triggering full page; child windows are narrower and
            # fall through to the boundary check below.
            if (start, end) == (0, 100) and offset == 0:
                return [_row(price="0"), _row(price="1")]
            # Any window whose [start, end] range includes ts=50 returns the
            # boundary trade (inclusive-inclusive, as the real API does) --
            # exercises both children if they overlap.
            if start <= 50 <= end:
                return [boundary_row]
            return []

        process_window(store, window, fetch_fn=fetch, page_size=2, offset_cap=3)
        # Drain the two bisected children.
        for _ in range(2):
            child = store.claim_next_window("trades")
            process_window(store, child, fetch_fn=fetch, page_size=2, offset_cap=3)

        boundary_rows = [t for t in store.trades if t["transactionHash"] == "0xboundary"]
        assert len(boundary_rows) == 1

    def test_window_too_narrow_to_bisect_raises_and_marks_failed(self):
        store = FakeStore()
        store.enqueue("trades", 0, 1)  # width 1s, below 2*MIN_WINDOW_SECONDS
        window = store.claim_next_window("trades")

        def fetch(start, end, limit, offset):
            return [_row(price=str(offset)), _row(price=str(offset + 1))]  # always full

        with pytest.raises(IngestError):
            process_window(store, window, fetch_fn=fetch, page_size=2, offset_cap=5)

        assert store.status_of(window.id) == "failed"

    def test_transient_fetch_error_retries_then_succeeds(self):
        # The exact bug this guards against: a live 408 timeout hit the very
        # first market of a real ingestion run with zero retry, killing it.
        store = FakeStore()
        store.enqueue("trades", 0, 100)
        window = store.claim_next_window("trades")
        calls = {"n": 0}
        sleeps = []

        def fetch(start, end, limit, offset):
            calls["n"] += 1
            if calls["n"] < 3:
                raise VendorError("408 Request Timeout")
            return [_row(price="0")]  # short page -> done

        process_window(store, window, fetch_fn=fetch, page_size=2, offset_cap=1000, sleep_fn=sleeps.append)

        assert store.status_of(window.id) == "done"
        assert calls["n"] == 3
        assert sleeps == [2, 4]

    def test_exhausting_retries_marks_window_failed(self):
        store = FakeStore()
        store.enqueue("trades", 0, 100)
        window = store.claim_next_window("trades")

        def fetch(start, end, limit, offset):
            raise VendorError("408 Request Timeout")

        with pytest.raises(IngestError):
            process_window(store, window, fetch_fn=fetch, page_size=2, offset_cap=1000, sleep_fn=lambda _: None)

        assert store.status_of(window.id) == "failed"

    def test_progress_persisted_between_pages(self):
        store = FakeStore()
        store.enqueue("trades", 0, 100)
        window = store.claim_next_window("trades")

        def fetch(start, end, limit, offset):
            if offset == 0:
                return [_row(price="0"), _row(price="1")]
            return [_row(price="2")]  # short page on the second call -> done

        process_window(store, window, fetch_fn=fetch, page_size=2, offset_cap=1000)

        assert store.status_of(window.id) == "done"
        assert len(store.trades) == 3


@pytest.mark.unit
class TestCrossPageDuplicates:
    """A tx sweeping the book can produce two fills identical on every
    natural-key field (same tx/wallet/asset/side/price/size/timestamp). If
    the two happen to land in different pages, ordinals must still keep
    incrementing (1, not 0 again) instead of colliding and silently
    dropping the second fill. This is exactly the case an earlier,
    batch-local-only ordinal design got wrong.
    """

    def test_duplicate_fill_in_next_page_gets_next_ordinal_not_zero(self):
        store = FakeStore()
        store.enqueue("trades", 0, 100)
        window = store.claim_next_window("trades")

        dup = _row(tx="0xsweep", price="0.42", size="7", ts=10)

        def fetch(start, end, limit, offset):
            if offset == 0:
                return [dup, _row(price="0.99")]  # dup lands last in page 1
            if offset == 2:
                return [dup]  # its exact duplicate leads page 2, then exhausted

        process_window(store, window, fetch_fn=fetch, page_size=2, offset_cap=1000)

        stored_dups = [t for t in store.trades if t["transactionHash"] == "0xsweep"]
        assert len(stored_dups) == 2
        assert sorted(t["dup_ordinal"] for t in stored_dups) == [0, 1]


@pytest.mark.unit
class TestSeedAndRunBackfill:
    def test_seed_is_a_noop_once_a_window_exists(self):
        store = FakeStore()
        seed_backfill(store, "trades", 0, 100)
        seed_backfill(store, "trades", 0, 100)

        assert len({w["window"].id for w in store._windows.values() if w["window"].scope == "trades"}) == 1

    def test_run_backfill_drains_bisected_children_too(self):
        store = FakeStore()
        seed_backfill(store, "trades", 0, 100)

        def fetch(start, end, limit, offset):
            # Force exactly one bisection: full page on a wide window,
            # short pages (exhausted) on the halves produced by it.
            width = end - start
            if width > 50:
                return [_row(price=str(offset)), _row(price=str(offset + 1))]
            return [_row(price=f"{start}-{offset}")]

        processed = run_backfill(store, "trades", fetch_fn=fetch, page_size=2, offset_cap=5)

        assert processed == 3  # original window (superseded) + 2 children (done)
        statuses = [w["status"] for w in store._windows.values()]
        assert statuses.count("superseded") == 1
        assert statuses.count("done") == 2


@pytest.mark.integration
def test_postgres_store_roundtrip():
    dsn = os.environ.get("POLYMARKET_TEST_DB_URL")
    if not dsn:
        pytest.skip("POLYMARKET_TEST_DB_URL not set; skipping real-Postgres integration test")

    psycopg = pytest.importorskip("psycopg")
    from tradingagents.polymarket_wallets import db as db_module

    conn = psycopg.connect(dsn)
    try:
        db_module.apply_schema(conn)
        store = db_module.PostgresTradeWindowStore(conn)
        seed_backfill(store, "test-scope", 0, 10)

        def fetch(start, end, limit, offset):
            return [_row(tx="0xint", price=str(offset))]

        processed = run_backfill(store, "test-scope", fetch_fn=fetch)
        assert processed == 1
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM polymarket_trades WHERE transaction_hash = '0xint'")
            cur.execute("DELETE FROM polymarket_ingest_windows WHERE scope = 'test-scope'")
        conn.commit()
        conn.close()
