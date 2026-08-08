"""Unit tests for the Polymarket Data API client (dataflows/polymarket_data_api.py)."""

from unittest import TestCase, mock

import pytest
import requests

from tradingagents.dataflows import polymarket_data_api
from tradingagents.dataflows.errors import VendorError, VendorRateLimitError


def _response(status_code: int, json_body=None):
    resp = mock.Mock(spec=requests.Response)
    resp.status_code = status_code
    resp.json.return_value = json_body or []
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"{status_code} error")
    else:
        resp.raise_for_status.side_effect = None
    return resp


@pytest.mark.unit
class TestFetchTrades(TestCase):
    @mock.patch.object(polymarket_data_api.requests, "get")
    def test_returns_parsed_json_on_success(self, mock_get):
        mock_get.return_value = _response(200, [{"transactionHash": "0xabc"}])

        result = polymarket_data_api.fetch_trades(start=0, end=100, limit=500, offset=0)

        self.assertEqual(result, [{"transactionHash": "0xabc"}])

    @mock.patch.object(polymarket_data_api.requests, "get")
    def test_passes_taker_only_false_explicitly(self, mock_get):
        mock_get.return_value = _response(200, [])

        polymarket_data_api.fetch_trades(start=0, end=100, limit=500, offset=0)

        params = mock_get.call_args.kwargs["params"]
        self.assertEqual(params["takerOnly"], "false")
        self.assertEqual(params["start"], 0)
        self.assertEqual(params["end"], 100)
        self.assertEqual(params["limit"], 500)
        self.assertEqual(params["offset"], 0)

    @mock.patch.object(polymarket_data_api.requests, "get")
    def test_market_param_included_when_set(self, mock_get):
        mock_get.return_value = _response(200, [])

        polymarket_data_api.fetch_trades(start=0, end=100, market="0xabc")

        self.assertEqual(mock_get.call_args.kwargs["params"]["market"], "0xabc")

    @mock.patch.object(polymarket_data_api.requests, "get")
    def test_market_param_omitted_when_none(self, mock_get):
        mock_get.return_value = _response(200, [])

        polymarket_data_api.fetch_trades(start=0, end=100)

        self.assertNotIn("market", mock_get.call_args.kwargs["params"])

    @mock.patch.object(polymarket_data_api.requests, "get")
    def test_429_raises_vendor_rate_limit_error(self, mock_get):
        mock_get.return_value = _response(429)

        with self.assertRaises(VendorRateLimitError):
            polymarket_data_api.fetch_trades(start=0, end=100)

    @mock.patch.object(polymarket_data_api.requests, "get")
    def test_500_raises_vendor_error(self, mock_get):
        mock_get.return_value = _response(500)

        with self.assertRaises(VendorError):
            polymarket_data_api.fetch_trades(start=0, end=100)
