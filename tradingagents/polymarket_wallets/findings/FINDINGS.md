# Polymarket wallet-tracking: findings and close-out

Deterministic-layer pipeline (crawl → resolve → ingest → gate check) built and
run against a scratch Postgres instance. Conclusion: **insufficient
independent-sample population to build a wallet ranking. Stopped before
`analytics.py`.**

## What was run

- Market inventory: 1,095,382 markets, full 6-month closedTime-anchored crawl
  (May 9 – Aug 8, 2026), metadata only.
- Resolution classification: all 1,095,382 markets classified via
  `resolve_outcomes.classify_resolution` (pure, DB-driven, no network calls).
- Category scope: **politics + tech-progress only**. Sports (57% of markets
  and volume) and crypto (23%) dropped as uncopyable by construction. Macro
  dropped: its row-share (18-19%) was ~2.3x its volume-share (8.2%) relative
  to politics — the pre-committed drop criterion.
- Stage-1 trade ingestion: 104 markets (politics + tech-progress, ≥$500K
  volume, closed in the fixed window `2026-07-11 09:44:53 UTC` –
  `2026-08-08 09:44:53 UTC`, i.e. the last 28 days as of the ingestion run).
  Full trade history pulled per market (not windowed to those 28 days) via
  `market`-scoped fetches. **4,018,611 trade rows.**
- Event-correlation typing: 965 politics+macro multi-market events classified
  (mutually_exclusive / nested_ladder / independent) — used by the Goal 2
  gate query, not rebuilt for the politics+tech-progress-only stage-1 scope
  specifically, since it operates on `event_slug`, not category.

## The gate result (see `goal2_wallet_distribution.csv` for full data)

Distinct wallets holding a position to resolution on a scoped market, counted
per **independent, event-clustered observation** (mutually_exclusive and
nested_ladder both collapse to n=1 per event; only genuinely independent
bundles count near face value):

| N | wallets clearing N |
|---|---|
| 10 | 15 |
| 20 | 0 |
| 30 | 0 |

41,539 distinct wallets touched the scoped population; 84.5% of them
(35,122) have exactly **one** independent observation. Maximum observed:
n=12 (2 wallets).

**Verdict: no usable population. This is a wide margin, not a borderline
miss.**

## Data integrity note (does not affect the gate result)

~76% of raw trade rows are exact-duplicate-natural-key rows from real
automated market-making/order-splitting bot behavior (verified: pagination
is deterministic — proven via a positional-overlap test and an
identical-repeat test — and duplicate rows cluster overwhelmingly on fixed,
often round, clip sizes for a small number of wallets). Not a pipeline bug.
Left in place (does not affect Goal 2, which counts distinct wallet/event
pairs, not raw trade rows). Full evidence in the session transcript.

Two real bugs *were* found and fixed during this work, both covered by
regression tests:
1. Bisection children shared the midpoint on both sides
   (`[start, mid]`/`[mid, end]`) against an API that is inclusive on BOTH
   `start` and `end` — every bisection duplicated the boundary second's
   trades. Fixed to `[start, mid]`/`[mid+1, end]`.
2. No retry/backoff on transient fetch failures (408/500/429) anywhere in
   the ingestion path — a live 408 killed a run outright. Fixed via a shared
   `dataflows/retry.py` used by both the market crawler and trade ingestion.

## How to resume

If you want to test the counter-argument from Goal 3 (that a longer or
catalyst-spanning window reveals a qualitatively different, more systematic
wallet population rather than just a thinner version of the same one):

**What a 91-day (or longer) re-run requires:**
- Market crawl: already have the full 6-month metadata (1,095,382 markets,
  already classified) — no re-crawl needed for market selection itself.
- Scope: politics + tech-progress, same category rules as this run (see
  `stage1_market_selection.csv` for the exact classifier SQL used, embedded
  in the query comments / this session's transcript).
- Floor: **re-derive, don't reuse $500K blindly.** The floor was calibrated
  against a 4-week sample; a 91-day window changes the volume distribution
  shape enough that the floor-vs-row-count tradeoff should be recomputed
  (repeat the per-market power-law projection: `trades ≈ 0.49 × volume^0.735`,
  fit from 13 real time-bisected probes, R²=0.93 — recalibrate this too if
  the market mix looks different at 91 days).
- Projected rows: politics-only at $500K floor over the full 91-day window
  was estimated at ~2.6M rows (see session transcript); politics+tech-progress
  would be somewhat higher. Recompute before committing to ingest.
- Event-correlation typing: rerun `classify_correlation` logic (embedded in
  session transcript, not yet a standalone module) against the newly-scoped
  event set.

**Falsification condition — state this explicitly before starting:** the
result that would overturn this run's STOP recommendation is **a
population — not a handful — of wallets clearing n≥30 independent,
held-to-resolution observations.** Two or three wallets crossing 30 by
extrapolation is not sufficient; that was already anticipated (the top 2
wallets in 28 days reached n=12, which linearly extrapolates to ~n=39 over
91 days) and does not change the recommendation on its own, because it
would rescue a handful of individuals, not produce a rankable population.
The bar is a population large enough that a shrinkage-based ranking in
`analytics.py` would have real cross-sectional signal to work with — on the
order of dozens to hundreds of wallets clearing n≥30, not single digits.

## Artifacts in this directory

- `schema.sql` reference: see `../schema.sql` (versioned, confirmed to match
  the live scratch DB schema exactly at close-out — same 6 tables, same
  columns, same `resolution_status` CHECK constraint including
  `UMA_PROPOSED`).
- `row_counts.txt` — row count per table at close-out.
- `goal2_wallet_distribution.csv` — full independent_n → wallet_count
  distribution.
- `stage1_market_selection.csv` — all 104 markets ingested, with
  `condition_id`, category, volume, closed_time, question — reproducible
  sample definition.
