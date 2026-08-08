"""Unit tests for polymarket_wallets/market_inventory.py."""

from datetime import datetime, timezone

import pytest

from tradingagents.dataflows.errors import VendorError
from tradingagents.polymarket_wallets.market_inventory import (
    crawl_resolved_markets,
    to_row,
)


class FakeMarketStore:
    def __init__(self):
        self.upserted: list[dict] = []

    def upsert_markets(self, rows: list[dict]) -> None:
        self.upserted.extend(rows)


def _market(cid, closed_time, closed=True):
    return {
        "id": "1",
        "conditionId": cid,
        "question": f"Q for {cid}",
        "slug": cid,
        "closed": closed,
        "closedTime": closed_time,
        "volumeNum": 100.0,
        "umaResolutionStatus": "resolved",
        "outcomePrices": '["1", "0"]',
        "outcomes": '["Yes", "No"]',
    }


@pytest.mark.unit
class TestToRow:
    def test_maps_gamma_fields_to_db_row(self):
        m = _market("0xabc", "2026-08-01 12:00:00+00")
        row = to_row(m)
        assert row["condition_id"] == "0xabc"
        assert row["question"] == "Q for 0xabc"
        assert row["closed"] is True
        assert row["volume_num"] == 100.0

    def test_event_slug_from_first_event(self):
        m = _market("0xabc", "2026-08-01 12:00:00+00")
        m["events"] = [{"slug": "event-slug-1"}]
        row = to_row(m)
        assert row["event_slug"] == "event-slug-1"

    def test_no_events_gives_none_event_slug(self):
        m = _market("0xabc", "2026-08-01 12:00:00+00")
        row = to_row(m)
        assert row["event_slug"] is None


@pytest.mark.unit
class TestCrawlResolvedMarkets:
    def test_stops_at_first_market_below_cutoff_within_a_page(self):
        cutoff = datetime(2026, 8, 1, tzinfo=timezone.utc)
        store = FakeMarketStore()
        page = {
            "markets": [
                _market("0x1", "2026-08-05 00:00:00+00"),
                _market("0x2", "2026-08-03 00:00:00+00"),
                _market("0x3", "2026-07-20 00:00:00+00"),  # below cutoff
                _market("0x4", "2026-07-01 00:00:00+00"),  # also below, must not be kept
            ],
            "next_cursor": "should-never-be-used",
        }

        def fetch(**kwargs):
            return page

        total = crawl_resolved_markets(store, cutoff, fetch_fn=fetch)

        assert total == 2
        assert {r["condition_id"] for r in store.upserted} == {"0x1", "0x2"}

    def test_pages_across_cursor_until_cutoff_crossed(self):
        cutoff = datetime(2026, 8, 1, tzinfo=timezone.utc)
        store = FakeMarketStore()
        pages = {
            None: {
                "markets": [_market("0x1", "2026-08-05 00:00:00+00")],
                "next_cursor": "cursor-2",
            },
            "cursor-2": {
                "markets": [_market("0x2", "2026-08-02 00:00:00+00")],
                "next_cursor": "cursor-3",
            },
            "cursor-3": {
                "markets": [_market("0x3", "2026-07-15 00:00:00+00")],  # crosses cutoff
                "next_cursor": "cursor-4",
            },
        }
        calls = []

        def fetch(after_cursor=None, **kwargs):
            calls.append(after_cursor)
            return pages[after_cursor]

        total = crawl_resolved_markets(store, cutoff, fetch_fn=fetch)

        assert total == 2
        assert calls == [None, "cursor-2", "cursor-3"]  # never fetched cursor-4
        assert {r["condition_id"] for r in store.upserted} == {"0x1", "0x2"}

    def test_stops_when_next_cursor_is_none(self):
        cutoff = datetime(2020, 1, 1, tzinfo=timezone.utc)  # far past, nothing crosses it
        store = FakeMarketStore()

        def fetch(**kwargs):
            return {"markets": [_market("0x1", "2026-08-05 00:00:00+00")], "next_cursor": None}

        total = crawl_resolved_markets(store, cutoff, fetch_fn=fetch)

        assert total == 1

    def test_empty_page_stops_crawl(self):
        cutoff = datetime(2020, 1, 1, tzinfo=timezone.utc)
        store = FakeMarketStore()

        def fetch(**kwargs):
            return {"markets": [], "next_cursor": "irrelevant"}

        total = crawl_resolved_markets(store, cutoff, fetch_fn=fetch)

        assert total == 0
        assert store.upserted == []

    def test_market_with_unparseable_closed_time_is_treated_as_below_cutoff(self):
        cutoff = datetime(2020, 1, 1, tzinfo=timezone.utc)
        store = FakeMarketStore()
        m = _market("0x1", None)  # no closedTime at all

        def fetch(**kwargs):
            return {"markets": [m], "next_cursor": None}

        total = crawl_resolved_markets(store, cutoff, fetch_fn=fetch)

        assert total == 0


@pytest.mark.unit
class TestRetryBackoff:
    def test_transient_error_retries_then_succeeds(self):
        cutoff = datetime(2020, 1, 1, tzinfo=timezone.utc)
        store = FakeMarketStore()
        calls = {"n": 0}
        sleeps = []

        def fetch(**kwargs):
            calls["n"] += 1
            if calls["n"] < 3:
                raise VendorError("502 Bad Gateway")
            return {"markets": [_market("0x1", "2026-08-05 00:00:00+00")], "next_cursor": None}

        total = crawl_resolved_markets(store, cutoff, fetch_fn=fetch, sleep_fn=sleeps.append)

        assert total == 1
        assert calls["n"] == 3
        assert sleeps == [2, 4]  # exponential backoff: 2s, then 4s

    def test_exhausting_retries_raises(self):
        cutoff = datetime(2020, 1, 1, tzinfo=timezone.utc)
        store = FakeMarketStore()

        def fetch(**kwargs):
            raise VendorError("502 Bad Gateway")

        with pytest.raises(VendorError):
            crawl_resolved_markets(store, cutoff, fetch_fn=fetch, sleep_fn=lambda _: None)
