"""The three trading strategies.

Every strategy returns a DataFrame with the same two core columns:

* ``position``    - how many units of the strategy we want to hold after the close
                    on that day (+1 long, -1 short, 0 flat). Decided with data up
                    to and including that close.
* ``unit_return`` - the return earned on day t by holding one unit from the close
                    of day t-1 to the close of day t.

The backtester always pairs ``position`` on day t-1 with ``unit_return`` on
day t, so a signal can never trade on the same price that produced it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _hysteresis(z: np.ndarray, entry: float, exit_: float, allow_short: bool) -> np.ndarray:
    """Enter when |z| crosses ``entry``, hold until z comes back inside ``exit_``.

    Below -entry we go long (price is unusually cheap); above +entry we go
    short (unusually expensive).
    """
    pos = np.zeros(len(z))
    cur = 0.0
    for i, v in enumerate(z):
        if np.isnan(v):
            cur = 0.0
        elif cur == 0:
            if v < -entry:
                cur = 1.0
            elif v > entry and allow_short:
                cur = -1.0
        elif cur > 0 and v >= -exit_:
            cur = 0.0
        elif cur < 0 and v <= exit_:
            cur = 0.0
        pos[i] = cur
    return pos


def momentum(close: pd.Series, fast: int = 20, slow: int = 100) -> pd.DataFrame:
    """Trend following: be long while the fast moving average is above the slow one
    and price is above the slow average. Built for steady uptrends (Bull)."""
    sma_f = close.rolling(fast).mean()
    sma_s = close.rolling(slow).mean()
    pos = ((sma_f > sma_s) & (close > sma_s)).astype(float)
    pos[sma_s.isna()] = 0.0
    return pd.DataFrame({
        "position": pos,
        "unit_return": close.pct_change(),
        "sma_fast": sma_f,
        "sma_slow": sma_s,
    })


def mean_reversion(close: pd.Series, lookback: int = 20, entry_z: float = 1.0,
                   exit_z: float = 0.0, allow_short: bool = True) -> pd.DataFrame:
    """Buy dips and sell rips around a moving average. Used in volatile selloffs (Bear), where it backtested best.

    z-score = (price - 20-day average) / 20-day standard deviation.
    """
    mean = close.rolling(lookback).mean()
    std = close.rolling(lookback).std()
    z = (close - mean) / std
    pos = _hysteresis(z.values, entry_z, exit_z, allow_short)
    return pd.DataFrame({
        "position": pos,
        "unit_return": close.pct_change(),
        "zscore": z,
        "band_mid": mean,
        "band_low": mean - entry_z * std,
        "band_high": mean + entry_z * std,
    }, index=close.index)


def pairs(close_a: pd.Series, close_b: pd.Series, lookback: int = 60,
          entry_z: float = 2.0, exit_z: float = 0.5) -> pd.DataFrame:
    """Statistical arbitrage on two related assets. Market-neutral, so it can hold
    up when the whole market falls (Bear).

    1. Estimate a rolling hedge ratio beta from a regression of log(A) on log(B).
    2. spread = log(A) - beta * log(B). When the spread is far from normal,
       bet that it snaps back: long A / short beta*B, or the reverse.
    """
    la, lb = np.log(close_a), np.log(close_b)
    beta = la.rolling(lookback).cov(lb) / lb.rolling(lookback).var()
    spread = la - beta * lb
    z = (spread - spread.rolling(lookback).mean()) / spread.rolling(lookback).std()
    pos = _hysteresis(z.values, entry_z, exit_z, allow_short=True)

    ra, rb = close_a.pct_change(), close_b.pct_change()
    b_prev = beta.shift(1)  # hedge ratio known when the position was opened
    # One "unit" = $1 gross across both legs, so it is comparable to the others.
    unit = (ra - b_prev * rb) / (1 + b_prev.abs())
    return pd.DataFrame({
        "position": pos,
        "unit_return": unit,
        "zscore": z,
        "beta": beta,
        "spread": spread,
    }, index=close_a.index)


STRATEGY_INFO = {
    "Momentum": {
        "regime": "Bull",
        "idea": "Ride the wave. Buy when prices are trending up, and sell when the trend ends.",
        "why": "When the market is calmly going up, things that are rising tend to keep rising for a while.",
        "risk": "When the market goes back and forth, it keeps buying and selling at the wrong times.",
    },
    "Mean Reversion": {
        "regime": "Bear",
        "idea": "Buy when the price drops unusually low, and sell when it gets unusually high.",
        "why": "In a panicky selloff, prices often overshoot and snap back, like a rubber band. The backtest showed this is the only mood where it made money.",
        "risk": "A 'cheap' price can keep getting cheaper. That's why it only gets 70% of the money and the rest stays in cash.",
    },
    "Pairs": {
        "regime": "Optional",
        "idea": "Take two things that usually move together. When one gets ahead, bet they'll come back together.",
        "why": "It bets on one and against the other at the same time, so if the whole market falls, the two bets mostly cancel out.",
        "risk": "Sometimes the two stop moving together for good, and the gap never closes. It lost money in every mood on SPY/QQQ, so it's off by default (you can turn it on in the allocation settings).",
    },
}


def run_all(prices: pd.DataFrame, ticker: str, pair_ticker: str, s) -> dict[str, pd.DataFrame]:
    """Run every strategy with the settings object ``s``."""
    a, b = prices[ticker], prices[pair_ticker]
    return {
        "Momentum": momentum(a, s.mom_fast, s.mom_slow),
        "Mean Reversion": mean_reversion(a, s.mr_lookback, s.mr_entry_z, s.mr_exit_z,
                                         allow_short=s.allow_short),
        "Pairs": pairs(a, b, s.pairs_lookback, s.pairs_entry_z, s.pairs_exit_z),
    }
