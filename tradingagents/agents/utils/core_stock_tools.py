from datetime import datetime
from typing import Annotated

from langchain_core.tools import tool

from tradingagents.dataflows.interface import route_to_vendor


def _validate_date(label: str, value: str) -> str | None:
    """Return a retry message if ``value`` is not a YYYY-MM-DD calendar date.

    A model can emit a malformed date (e.g. '2023-19-05'); the vendor parses it
    with strptime, which raises and crashes the whole run. Guard at the tool
    boundary and hand the model a correctable message instead, mirroring how the
    macro and prediction-market tools degrade rather than raise.
    """
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except (ValueError, TypeError):
        return (
            f"Invalid {label} '{value}': expected a YYYY-MM-DD calendar date "
            f"(e.g. 2024-11-01). Re-issue the call with a valid date."
        )
    return None


@tool
def get_stock_data(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """
    Retrieve stock price data (OHLCV) for a given ticker symbol.
    Uses the configured core_stock_apis vendor.
    Args:
        symbol (str): Ticker symbol of the company, e.g. AAPL, TSM
        start_date (str): Start date in yyyy-mm-dd format
        end_date (str): End date in yyyy-mm-dd format
    Returns:
        str: A formatted dataframe containing the stock price data for the specified ticker symbol in the specified date range.
    """
    for label, value in (("start_date", start_date), ("end_date", end_date)):
        message = _validate_date(label, value)
        if message:
            return message
    return route_to_vendor("get_stock_data", symbol, start_date, end_date)
