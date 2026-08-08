-- Polymarket wallet-tracking pipeline schema.
-- Applied idempotently (CREATE ... IF NOT EXISTS) by db.apply_schema().

CREATE TABLE IF NOT EXISTS polymarket_markets (
    condition_id         text PRIMARY KEY,
    gamma_id              text,
    question              text NOT NULL,
    slug                  text,
    event_slug            text,
    category               text,  -- raw Gamma category field; often NULL, revise via SQL over `question`
    created_at            timestamptz,
    end_date              timestamptz,  -- SCHEDULED end date. Diverges from closed_time for long-horizon
                                          -- markets (verified directly: Feb-scheduled markets closing in
                                          -- Aug) -- do not use this as a resolution-date filter.
    closed_time           timestamptz,  -- ACTUAL resolution timestamp; the real 6-month-window anchor.
    closed                boolean NOT NULL DEFAULT false,
    volume_num            numeric,  -- total traded volume in USD, as reported by Gamma at crawl time
    liquidity_num         numeric,  -- Gamma's order-book depth snapshot AT CRAWL TIME. On an already-
                                      -- resolved market the book has emptied, so this is NOT live depth --
                                      -- captured for audit/still-open markets only, never gate on it here.
    -- Raw Gamma resolution signal, stored for audit / reclassification
    -- without a network round-trip (see resolve_outcomes.py).
    uma_resolution_status_raw text,
    -- Market-level outcome. Literal enum requested for the primary binary
    -- case (RESOLVED_YES/RESOLVED_NO); winning_outcome_index below carries
    -- the actual winning index so categorical (>2 outcome) markets are still
    -- representable without abusing the YES/NO names.
    resolution_status    text NOT NULL DEFAULT 'UNRESOLVED'
        CHECK (resolution_status IN
            ('UNRESOLVED', 'UMA_PROPOSED', 'RESOLVED_YES', 'RESOLVED_NO', 'INVALID', 'DISPUTED', 'SPLIT')),
    winning_outcome_index int,
    outcome_prices_raw   jsonb,
    outcomes_raw         jsonb,
    resolved_at          timestamptz,
    last_synced_at       timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_polymarket_markets_closed_time ON polymarket_markets (closed_time);
CREATE INDEX IF NOT EXISTS idx_polymarket_markets_resolution_status ON polymarket_markets (resolution_status);
CREATE INDEX IF NOT EXISTS idx_polymarket_markets_volume ON polymarket_markets (volume_num);

CREATE TABLE IF NOT EXISTS polymarket_trades (
    id                bigserial PRIMARY KEY,
    transaction_hash  text NOT NULL,
    proxy_wallet      text NOT NULL,
    asset             text NOT NULL,
    condition_id      text NOT NULL,
    side              text NOT NULL CHECK (side IN ('BUY', 'SELL')),
    price             numeric NOT NULL,
    size              numeric NOT NULL,
    ts                timestamptz NOT NULL,
    outcome           text,
    outcome_index     int,
    -- Ordinal disambiguates multiple fills within one tx that are identical
    -- across every other column (rare, e.g. two dust-sized fills at the same
    -- price). See ingest_trades.py for how it's computed idempotently.
    dup_ordinal       int NOT NULL DEFAULT 0,
    ingested_at       timestamptz NOT NULL DEFAULT now(),
    UNIQUE (transaction_hash, proxy_wallet, asset, side, price, size, ts, dup_ordinal)
);

CREATE INDEX IF NOT EXISTS idx_polymarket_trades_wallet ON polymarket_trades (proxy_wallet, ts);
CREATE INDEX IF NOT EXISTS idx_polymarket_trades_condition ON polymarket_trades (condition_id);
-- Ordinal-assignment lookups filter by transaction_hash before grouping.
CREATE INDEX IF NOT EXISTS idx_polymarket_trades_txhash ON polymarket_trades (transaction_hash);

-- Backfill/ingestion work queue. A "window" is a [window_start, window_end)
-- epoch-second range being paged through the Data API /trades endpoint. Rows
-- are appended (bisection) rather than mutated in place so the queue is a
-- crash-safe audit trail of exactly what has and hasn't been fetched.
CREATE TABLE IF NOT EXISTS polymarket_ingest_windows (
    id             bigserial PRIMARY KEY,
    scope          text NOT NULL,
    window_start   bigint NOT NULL,
    window_end     bigint NOT NULL,
    status         text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'in_progress', 'done', 'superseded', 'failed')),
    next_offset    int NOT NULL DEFAULT 0,
    attempts       int NOT NULL DEFAULT 0,
    last_error     text,
    created_at     timestamptz NOT NULL DEFAULT now(),
    updated_at     timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_polymarket_ingest_windows_pending
    ON polymarket_ingest_windows (scope, status, window_start)
    WHERE status IN ('pending', 'in_progress');

-- Event-level correlation type, read by analytics.py before applying any
-- sample-size threshold. Three types, not two:
--   mutually_exclusive -- 1-of-N (e.g. "next PM": exactly one YES).
--   nested_ladder      -- monotonically nested thresholds (e.g. WTI hit
--                          $70/$80/$90: YES at $80 implies YES at $70).
--   independent         -- genuinely separate conditions under one event
--                          (e.g. earnings-call keyword bingo).
-- mutually_exclusive and nested_ladder both collapse to effective n~=1 for
-- a wallet's sample-size count; only independent counts near face value.
CREATE TABLE IF NOT EXISTS polymarket_event_correlation (
    event_slug         text PRIMARY KEY,
    correlation_type   text NOT NULL
        CHECK (correlation_type IN ('mutually_exclusive', 'nested_ladder', 'independent')),
    n_markets          int NOT NULL,
    n_yes              int NOT NULL,
    computed_at        timestamptz NOT NULL DEFAULT now()
);

-- Market selection criteria (volume floor, date range, category rules) that
-- bounds which markets/trades feed analytics.py. Append-only: each row is a
-- point-in-time decision, never mutated, so a wallet's min-sample threshold
-- can always be checked against the exact criteria that produced its data.
-- The active criteria is the most recent row: ORDER BY applied_at DESC LIMIT 1.
-- Not yet populated -- volume floor pending (see report).
CREATE TABLE IF NOT EXISTS polymarket_market_selection (
    id                 bigserial PRIMARY KEY,
    applied_at         timestamptz NOT NULL DEFAULT now(),
    date_range_start   timestamptz NOT NULL,
    date_range_end     timestamptz NOT NULL,
    volume_floor_usd   numeric NOT NULL,
    category_rules     jsonb NOT NULL,  -- {"include": [...], "exclude": [...], "classifier_version": "..."}
    notes              text
);

-- Populated by analytics.py (not built yet). Declared here so the schema is
-- applied once, up front; left empty until that phase is approved.
CREATE TABLE IF NOT EXISTS polymarket_wallet_stats (
    proxy_wallet           text PRIMARY KEY,
    computed_at            timestamptz NOT NULL DEFAULT now(),
    sample_size            int NOT NULL,
    effective_sample_size  numeric,
    gross_edge             numeric,
    net_edge               numeric,
    shrunk_net_edge        numeric,
    detail                 jsonb
);
