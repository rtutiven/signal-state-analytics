"""Live market data: latest price, today's intraday bars and market hours.

The regime model and strategies work on daily closing prices, so their
signals change once per day. This module adds the live layer on top: the
current price during the trading day, an intraday chart, and live valuation
of the paper account. Every function fails safely, returning None or an
empty result, so the app keeps working offline.
"""

from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import pandas as pd

NY = ZoneInfo("America/New_York")


def market_status(asset_class: str, now: datetime | None = None) -> tuple[bool, str]:
    """(is_open, label). Crypto trades 24/7; US stocks and ETFs 9:30-16:00 ET on weekdays.

    Exchange holidays are not modeled, so on a holiday this says "open" while
    prices simply won't move.
    """
    if asset_class == "Crypto":
        return True, "Crypto market: open 24/7"
    now = (now or datetime.now(NY)).astimezone(NY)
    if now.weekday() >= 5:
        return False, "Market closed (weekend)"
    if time(9, 30) <= now.time() < time(16, 0):
        return True, "Market open"
    if now.time() < time(9, 30):
        return False, "Market closed (opens 9:30 AM ET)"
    nxt = "Monday" if now.weekday() == 4 else "tomorrow"
    return False, f"Market closed (opens {nxt} 9:30 AM ET)"


def intraday(ticker: str, interval: str = "5m") -> pd.Series:
    """Prices for the most recent trading session, at ``interval`` spacing.

    Returns an empty Series if nothing can be downloaded.
    """
    try:
        import yfinance as yf

        df = yf.Ticker(ticker).history(period="5d", interval=interval, auto_adjust=True)
        if df is None or df.empty:
            return pd.Series(dtype=float, name=ticker)
        close = df["Close"].dropna()
        idx = pd.DatetimeIndex(close.index)
        idx = idx.tz_convert(NY) if idx.tz is not None else idx.tz_localize("UTC").tz_convert(NY)
        close.index = idx
        last_day = close.index[-1].date()
        session = close[close.index.date == last_day]
        session.name = ticker
        return session
    except Exception:
        return pd.Series(dtype=float, name=ticker)


def quote(ticker: str, daily_close: pd.Series | None = None) -> dict:
    """Latest price plus change vs the previous close.

    Uses the newest intraday bar when available, otherwise falls back to the
    last daily close (``source`` says which).
    """
    out = {"ticker": ticker, "price": None, "prev_close": None, "change": None,
           "as_of": None, "source": "unavailable", "session": pd.Series(dtype=float)}
    bars = intraday(ticker)
    if not bars.empty:
        out["price"] = float(bars.iloc[-1])
        out["as_of"] = bars.index[-1].to_pydatetime()
        out["source"] = "live"
        out["session"] = bars
        if daily_close is not None and len(daily_close):
            session_day = pd.Timestamp(bars.index[-1].date())
            prior = daily_close[daily_close.index < session_day]
            if len(prior):
                out["prev_close"] = float(prior.iloc[-1])
    elif daily_close is not None and len(daily_close) >= 2:
        out["price"] = float(daily_close.iloc[-1])
        out["prev_close"] = float(daily_close.iloc[-2])
        out["as_of"] = daily_close.index[-1].to_pydatetime()
        out["source"] = "last close"
    if out["price"] is not None and out["prev_close"]:
        out["change"] = out["price"] / out["prev_close"] - 1
    return out
