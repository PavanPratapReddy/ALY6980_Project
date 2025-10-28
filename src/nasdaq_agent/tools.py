from __future__ import annotations

from typing import Any, Dict

import yfinance as yf
from langchain.pydantic_v1 import BaseModel, Field
from langchain.tools import StructuredTool
from tenacity import retry, stop_after_attempt, wait_exponential


class StockTickerInput(BaseModel):
    ticker: str = Field(..., description="NASDAQ ticker symbol, e.g. AAPL")


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
def _collect_snapshot(ticker: str) -> Dict[str, Any]:
    stock = yf.Ticker(ticker)
    history = stock.history(period="5d", interval="1d", auto_adjust=True)
    if history.empty:
        raise ValueError(f"No history for ticker {ticker}")

    recent = history.tail(5)
    price = float(recent["Close"].iloc[-1])
    open_price = float(recent["Open"].iloc[-1])
    intraday_change_pct = ((price - open_price) / open_price) * 100
    weekly_change_pct = ((recent["Close"].iloc[-1] - recent["Close"].iloc[0]) / recent["Close"].iloc[0]) * 100

    info = stock.fast_info or {}

    recommendations = []
    try:
        rec_df = stock.recommendations.tail(5)
        for _, row in rec_df.iterrows():
            recommendations.append(
                {
                    "firm": str(row.get("Firm")),
                    "action": str(row.get("Action")),
                    "from_grade": str(row.get("From Grade")),
                    "to_grade": str(row.get("To Grade")),
                    "date": getattr(row, "name", None).isoformat() if getattr(row, "name", None) else None,
                }
            )
    except Exception:
        recommendations = []

    news_items = []
    try:
        for item in (stock.news or [])[:5]:
            news_items.append(
                {
                    "title": item.get("title"),
                    "publisher": item.get("publisher"),
                    "link": item.get("link"),
                }
            )
    except Exception:
        news_items = []

    return {
        "ticker": ticker.upper(),
        "current_price": round(price, 2),
        "open_price": round(open_price, 2),
        "intraday_change_pct": round(intraday_change_pct, 2),
        "weekly_change_pct": round(weekly_change_pct, 2),
        "market_cap": float(info.get("market_cap")) if info.get("market_cap") else None,
        "volume": float(info.get("volume")) if info.get("volume") else None,
        "pe_ratio": float(info.get("trailing_pe")) if info.get("trailing_pe") else None,
        "fifty_two_week_high": float(info.get("year_high")) if info.get("year_high") else None,
        "fifty_two_week_low": float(info.get("year_low")) if info.get("year_low") else None,
        "recommendations": recommendations,
        "news": news_items,
    }


def fetch_stock_snapshot(ticker: str) -> Dict[str, Any]:
    return _collect_snapshot(ticker)


stock_snapshot_tool = StructuredTool.from_function(
    func=fetch_stock_snapshot,
    name="fetch_stock_snapshot",
    description="Retrieve price performance, valuation metrics, recommendations, and news for a NASDAQ ticker.",
    args_schema=StockTickerInput,
)


__all__ = ["stock_snapshot_tool", "fetch_stock_snapshot"]
