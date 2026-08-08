"""Unit tests for polymarket_wallets/resolve_outcomes.py's classifier."""

import pytest

from tradingagents.polymarket_wallets.resolve_outcomes import classify_resolution


@pytest.mark.unit
class TestClassifyResolution:
    def test_not_closed_is_unresolved(self):
        status, idx = classify_resolution(False, None, None)
        assert status == "UNRESOLVED"
        assert idx is None

    def test_disputed_uma_status(self):
        status, idx = classify_resolution(True, "disputed", None)
        assert status == "DISPUTED"
        assert idx is None

    def test_proposed_uma_status_is_not_final_even_with_clean_prices(self):
        # Real case found in production data: closed=true, outcomePrices
        # already show a clean winner, but still inside UMA's challenge
        # window -- must not be scored as resolved.
        status, idx = classify_resolution(True, "proposed", ["1", "0"])
        assert status == "UMA_PROPOSED"
        assert idx is None

    def test_binary_yes_wins(self):
        status, idx = classify_resolution(True, "resolved", ["1", "0"])
        assert status == "RESOLVED_YES"
        assert idx == 0

    def test_binary_no_wins(self):
        status, idx = classify_resolution(True, "resolved", ["0", "1"])
        assert status == "RESOLVED_NO"
        assert idx == 1

    def test_json_string_prices_are_parsed(self):
        # Gamma actually encodes outcomePrices as a JSON-string array, not a
        # native list (see the existing polymarket.py vendor's _parse_json_list).
        status, idx = classify_resolution(True, "resolved", '["1", "0"]')
        assert status == "RESOLVED_YES"
        assert idx == 0

    def test_real_example_neither_side_settled_is_invalid(self):
        # Real Gamma data: a pre-UMA market (id 12, "Will Joe Biden get
        # Coronavirus before the election?") with outcomePrices ["0", "0"].
        status, idx = classify_resolution(True, "resolved", ["0", "0"])
        assert status == "INVALID"
        assert idx is None

    def test_fifty_fifty_split(self):
        status, idx = classify_resolution(True, "resolved", ["0.5", "0.5"])
        assert status == "SPLIT"
        assert idx is None

    def test_near_fifty_fifty_within_epsilon_is_split(self):
        status, idx = classify_resolution(True, "resolved", ["0.48", "0.52"])
        assert status == "SPLIT"

    def test_missing_prices_is_invalid(self):
        status, idx = classify_resolution(True, "resolved", None)
        assert status == "INVALID"
        assert idx is None

    def test_empty_prices_is_invalid(self):
        status, idx = classify_resolution(True, "resolved", [])
        assert status == "INVALID"

    def test_multiple_winners_is_invalid(self):
        status, idx = classify_resolution(True, "resolved", ["1", "1", "0"])
        assert status == "INVALID"

    def test_categorical_market_resolved_yes_with_winning_index(self):
        # >2 outcomes, one clean winner at index 2.
        status, idx = classify_resolution(True, "resolved", ["0", "0", "1", "0"])
        assert status == "RESOLVED_YES"
        assert idx == 2

    def test_malformed_prices_is_invalid(self):
        status, idx = classify_resolution(True, "resolved", ["not-a-number"])
        assert status == "INVALID"
