-- Polymarket wallet-tracking pipeline schema.
-- Applied idempotently (CREATE ... IF NOT EXISTS) by db.apply_schema().

CREATE TABLE IF NOT EXISTS polymarket_markets (
    condition_id        text PRIMARY KEY,
    question             text NOT NULL,
    slug                 text,
    event_slug           text,
    created_at           timestamptz,
    end_date             timestamptz,
    closed               boolean NOT NULL DEFAULT false,
    -- Market-level outcome. Literal enum requested for the primary binary
    -- case (RESOLVED_YES/RESOLVED_NO); winning_outcome_index below carries
    -- the actual winning index so categorical (>2 outcome) markets are still
    -- representable without abusing the YES/NO names.
    resolution_status    text NOT NULL DEFAULT 'UNRESOLVED'
        CHECK (resolution_status IN
            ('UNRESOLVED', 'RESOLVED_YES', 'RESOLVED_NO', 'INVALID', 'DISPUTED', 'SPLIT')),
    winning_outcome_index int,
    outcome_prices_raw   jsonb,
    outcomes_raw         jsonb,
    resolved_at          timestamptz,
    last_synced_at       timestamptz NOT NULL DEFAULT now()
);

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
