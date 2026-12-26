"""Performance statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def drawdown(returns: pd.Series) -> pd.Series:
    equity = (1 + returns.fillna(0)).cumprod()
    return equity / equity.cummax() - 1


def summarize(returns: pd.Series, periods_per_year: int = 252,
              exposure: pd.Series | None = None) -> dict:
    r = returns.dropna()
    if len(r) < 2:
        return {}
    equity = (1 + r).cumprod()
    years = len(r) / periods_per_year
    total = equity.iloc[-1] - 1
    cagr = equity.iloc[-1] ** (1 / years) - 1 if years > 0 and equity.iloc[-1] > 0 else np.nan
    vol = r.std() * np.sqrt(periods_per_year)
    sharpe = r.mean() / r.std() * np.sqrt(periods_per_year) if r.std() > 0 else np.nan
    downside = r[r < 0].std()
    sortino = r.mean() / downside * np.sqrt(periods_per_year) if downside and downside > 0 else np.nan
    mdd = drawdown(r).min()
    calmar = cagr / abs(mdd) if mdd < 0 and np.isfinite(cagr) else np.nan
    active = r[r != 0]
    out = {
        "Total return": total,
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max drawdown": mdd,
        "Calmar": calmar,
        "Win rate": (active > 0).mean() if len(active) else np.nan,
    }
    if exposure is not None:
        e = exposure.reindex(r.index).fillna(0)
        out["Time in market"] = (e.abs() > 1e-9).mean()
    return out


PCT_COLS = ["Total return", "CAGR", "Volatility", "Max drawdown", "Win rate", "Time in market"]


def format_table(df: pd.DataFrame) -> pd.DataFrame:
    """Human-readable version of a metrics table (strategies as rows)."""
    out = df.copy().astype(object)
    for c in df.columns:
        if c in PCT_COLS:
            out[c] = df[c].map(lambda v: "—" if pd.isna(v) else f"{v:.1%}")
        else:
            out[c] = df[c].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}")
    return out
