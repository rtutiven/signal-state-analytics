"""Price data: Yahoo Finance download with a local cache and an offline demo fallback."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"


def _cache_path(ticker: str) -> Path:
    return CACHE_DIR / f"{ticker.replace('/', '_')}.csv"


def download_close(ticker: str, start: str, end: str | None = None) -> pd.Series:
    """Download adjusted daily closes from Yahoo Finance (stocks, ETFs and crypto)."""
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # newer yfinance returns a column per ticker
        close = close.iloc[:, 0]
    close = close.dropna().astype(float)
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.name = ticker
    return close


def synthetic_close(ticker: str, start: str, end: str | None = None,
                    partner_of: pd.Series | None = None, crypto: bool = False) -> pd.Series:
    """Demo prices from a 3-regime Markov-switching model.

    Used when there is no internet connection so the whole app still runs.
    If ``partner_of`` is given, the series is cointegrated with it so the
    pairs strategy has something real to find.
    """
    seed = int(hashlib.md5(ticker.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    freq = "D" if crypto else "B"
    idx = pd.date_range(start, end or pd.Timestamp.today().normalize(), freq=freq)
    n = len(idx)
    scale = 1.8 if crypto else 1.0

    if partner_of is not None:
        base = np.log(partner_of.reindex(idx).ffill().bfill().values)
        beta = 0.9
        ou = np.zeros(n)
        for t in range(1, n):
            ou[t] = 0.96 * ou[t - 1] + rng.normal(0, 0.012 * scale)
        logp = beta * base + ou + np.log(50) - beta * base[0]
        return pd.Series(np.exp(logp), index=idx, name=ticker)

    #           Bull     Base     Bear
    mu = np.array([0.0009, 0.0001, -0.0015]) * scale
    sig = np.array([0.008, 0.012, 0.024]) * scale
    P = np.array([[0.985, 0.012, 0.003],
                  [0.015, 0.975, 0.010],
                  [0.010, 0.030, 0.960]])
    state = 0
    rets = np.empty(n)
    for t in range(n):
        state = rng.choice(3, p=P[state])
        rets[t] = rng.normal(mu[state], sig[state])
    price = 100 * np.exp(np.cumsum(rets))
    return pd.Series(price, index=idx, name=ticker)


def load_prices(ticker: str, pair_ticker: str, start: str, end: str | None = None,
                crypto: bool = False, use_cache: bool = True,
                allow_synthetic: bool = True) -> tuple[pd.DataFrame, str]:
    """Return a DataFrame with columns [ticker, pair_ticker] and the data source used.

    Order of preference: fresh download -> local cache -> synthetic demo data.
    """
    CACHE_DIR.mkdir(exist_ok=True)
    series, sources = {}, set()
    for tk in (ticker, pair_ticker):
        try:
            s = download_close(tk, start, end)
            if use_cache:
                s.to_frame("close").to_csv(_cache_path(tk))
            series[tk] = s
            sources.add("Yahoo Finance")
            continue
        except Exception:
            pass
        cp = _cache_path(tk)
        if use_cache and cp.exists():
            s = pd.read_csv(cp, index_col=0, parse_dates=True)["close"]
            s = s.loc[start:end] if end else s.loc[start:]
            s.name = tk
            series[tk] = s
            sources.add("local cache")
            continue
        if not allow_synthetic:
            raise RuntimeError(f"Could not download {tk} and no cached copy exists.")
        series[tk] = synthetic_close(tk, start, end, crypto=crypto,
                                     partner_of=series.get(ticker) if tk == pair_ticker else None)
        sources.add("demo data (offline)")

    df = pd.concat(series, axis=1).dropna()
    df = df[[ticker, pair_ticker]]
    return df, " + ".join(sorted(sources))
