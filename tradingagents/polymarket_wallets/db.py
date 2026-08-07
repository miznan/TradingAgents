"""Postgres connection, schema management, and the trade/window store.

This is the first Postgres dependency in the repo (everything else persists
to flat files). ``psycopg`` is only imported inside functions/methods so the
core package stays importable without the ``polymarket-db`` extra installed.

The connection is opened in psycopg's default (non-autocommit) mode
deliberately: ``PostgresTradeWindowStore.commit_page``/``commit_bisection``
each run several statements and call ``commit()`` exactly once at the end,
so a page's trade rows and its cursor advance land in one transaction. See
``ingest_trades.py``'s module docstring for why that atomicity is load-
bearing, not just tidiness.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from tradingagents.polymarket_wallets.ingest_trades import IngestWindow

if TYPE_CHECKING:
    import psycopg

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def connect(dsn: str) -> psycopg.Connection:
    import psycopg

    return psycopg.connect(dsn)


def apply_schema(conn: psycopg.Connection) -> None:
    """Idempotently create every table/index this pipeline needs."""
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()


class PostgresTradeWindowStore:
    """Postgres-backed implementation of ``ingest_trades.TradeWindowStore``."""

    def __init__(self, conn: psycopg.Connection):
        self._conn = conn

    def has_windows(self, scope: str) -> bool:
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM polymarket_ingest_windows WHERE scope = %s LIMIT 1",
                (scope,),
            )
            result = cur.fetchone() is not None
        self._conn.commit()
        return result

    def enqueue(self, scope: str, window_start: int, window_end: int) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO polymarket_ingest_windows (scope, window_start, window_end)
                VALUES (%s, %s, %s)
                """,
                (scope, window_start, window_end),
            )
        self._conn.commit()

    def claim_next_window(self, scope: str) -> IngestWindow | None:
        """Atomically pick the oldest pending/resumable window and lock it in.

        A single ``UPDATE ... RETURNING`` on the oldest matching row avoids a
        separate SELECT-then-UPDATE race if this is ever run concurrently.
        """
        with self._conn.cursor() as cur:
            cur.execute(
                """
                UPDATE polymarket_ingest_windows
                SET status = 'in_progress', attempts = attempts + 1, updated_at = now()
                WHERE id = (
                    SELECT id FROM polymarket_ingest_windows
                    WHERE scope = %s AND status IN ('pending', 'in_progress')
                    ORDER BY window_start ASC
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                )
                RETURNING id, window_start, window_end, next_offset
                """,
                (scope,),
            )
            row = cur.fetchone()
        self._conn.commit()
        if row is None:
            return None
        window_id, window_start, window_end, next_offset = row
        return IngestWindow(
            id=window_id,
            scope=scope,
            window_start=window_start,
            window_end=window_end,
            next_offset=next_offset,
        )

    def mark_failed(self, window: IngestWindow, error: str) -> None:
        with self._conn.cursor() as cur:
            cur.execute(
                """
                UPDATE polymarket_ingest_windows
                SET status = 'failed', last_error = %s, updated_at = now()
                WHERE id = %s
                """,
                (error, window.id),
            )
        self._conn.commit()

    def existing_counts_for_tx(self, tx_hashes: list[str]) -> dict[tuple, int]:
        if not tx_hashes:
            return {}
        with self._conn.cursor() as cur:
            cur.execute(
                """
                SELECT transaction_hash, proxy_wallet, asset, side, price, size, ts, count(*)
                FROM polymarket_trades
                WHERE transaction_hash = ANY(%s)
                GROUP BY transaction_hash, proxy_wallet, asset, side, price, size, ts
                """,
                (tx_hashes,),
            )
            rows = cur.fetchall()
        self._conn.commit()
        counts: dict[tuple, int] = {}
        for tx_hash, wallet, asset, side, price, size, ts, count in rows:
            key = (tx_hash, wallet, asset, side, str(price), str(size), int(ts.timestamp()))
            counts[key] = count
        return counts

    def commit_page(self, window: IngestWindow, rows: list[dict], next_offset: int | None) -> None:
        with self._conn.cursor() as cur:
            self._insert_trades(cur, rows)
            if next_offset is None:
                cur.execute(
                    "UPDATE polymarket_ingest_windows SET status = 'done', updated_at = now() WHERE id = %s",
                    (window.id,),
                )
            else:
                cur.execute(
                    """
                    UPDATE polymarket_ingest_windows
                    SET next_offset = %s, updated_at = now()
                    WHERE id = %s
                    """,
                    (next_offset, window.id),
                )
        self._conn.commit()

    def commit_bisection(self, window: IngestWindow, rows: list[dict], mid: int) -> None:
        with self._conn.cursor() as cur:
            self._insert_trades(cur, rows)
            cur.execute(
                "UPDATE polymarket_ingest_windows SET status = 'superseded', updated_at = now() WHERE id = %s",
                (window.id,),
            )
            cur.execute(
                """
                INSERT INTO polymarket_ingest_windows (scope, window_start, window_end)
                VALUES (%s, %s, %s), (%s, %s, %s)
                """,
                (window.scope, window.window_start, mid, window.scope, mid, window.window_end),
            )
        self._conn.commit()

    def _insert_trades(self, cur, rows: list[dict]) -> None:
        if not rows:
            return
        cur.executemany(
            """
            INSERT INTO polymarket_trades (
                transaction_hash, proxy_wallet, asset, condition_id, side,
                price, size, ts, outcome, outcome_index, dup_ordinal
            )
            VALUES (
                %(transactionHash)s, %(proxyWallet)s, %(asset)s, %(conditionId)s, %(side)s,
                %(price)s, %(size)s, to_timestamp(%(timestamp)s), %(outcome)s,
                %(outcomeIndex)s, %(dup_ordinal)s
            )
            ON CONFLICT (transaction_hash, proxy_wallet, asset, side, price, size, ts, dup_ordinal)
            DO NOTHING
            """,
            rows,
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid only
        return f"PostgresTradeWindowStore({self._conn!r})"
