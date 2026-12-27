"""Regime router and backtest engine."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import metrics, strategies
from .config import Settings
from .data import load_prices
from .regime import RegimeDetector, RegimeSummary

STRATS = ["Momentum", "Mean Reversion", "Pairs"]
VOL_WINDOW = 20


@dataclass
class BacktestResult:
    settings: Settings
    prices: pd.DataFrame
    data_source: str
    regimes: pd.DataFrame
    regime_summary: RegimeSummary
    signals: dict                 # strategy name -> strategy DataFrame
    weights: pd.DataFrame         # regime-driven allocation per strategy
    exposures: pd.DataFrame       # final position per strategy after sizing
    returns: pd.DataFrame         # daily returns: Regime Portfolio, each strategy, benchmarks
    metrics: pd.DataFrame
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    raw_regimes: pd.DataFrame = field(default_factory=pd.DataFrame)  # for warm starts


def regime_weights(regimes: pd.DataFrame, allocation: dict, soft: bool) -> pd.DataFrame:
    """How much capital each strategy gets on each day.

    Soft routing blends the allocations by regime probability, so a market that
    is 60% Bull / 40% Base gets 60% of the Bull mix and 40% of the Base mix.
    Hard routing uses only the single most likely regime.
    """
    names = [c[2:-1] for c in regimes.columns if c.startswith("P(")]
    w = pd.DataFrame(0.0, index=regimes.index, columns=STRATS)
    for r in names:
        share = regimes[f"P({r})"] if soft else (regimes["regime"] == r).astype(float)
        for s in STRATS:
            w[s] += share * allocation.get(r, {}).get(s, 0.0)
    return w


def adaptive_allocation(regimes: pd.DataFrame, standalone_returns: pd.DataFrame,
                        fallback: dict, soft: bool, min_obs: int = 60) -> pd.DataFrame:
    """Learn the allocation from history instead of using fixed rules.

    For each regime, look back at every *earlier* day that was in that regime
    and measure each strategy's risk-adjusted return (mean / std) on those
    days. Strategies with a positive record get capital in proportion to it;
    strategies with a negative record get none. Until a regime has
    ``min_obs`` days of history, the fixed rule-based allocation is used.

    Everything is computed with data up to the previous day, so there is no
    look-ahead.
    """
    names = [c[2:-1] for c in regimes.columns if c.startswith("P(")]
    reg_prev = regimes["regime"].shift(1).reindex(standalone_returns.index)
    rets = standalone_returns[STRATS]
    w = pd.DataFrame(0.0, index=regimes.index, columns=STRATS)
    for r in names:
        mask = (reg_prev == r).astype(float)
        cnt = mask.cumsum().shift(1)
        s1 = rets.mul(mask, axis=0).cumsum().shift(1)
        s2 = (rets ** 2).mul(mask, axis=0).cumsum().shift(1)
        mean = s1.div(cnt, axis=0)
        var = (s2.div(cnt, axis=0) - mean ** 2).clip(lower=1e-12)
        score = (mean / np.sqrt(var)).clip(lower=0)
        learned = score.div(score.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
        fixed = pd.DataFrame({s: fallback.get(r, {}).get(s, 0.0) for s in STRATS}, index=rets.index)
        enough = (cnt >= min_obs)
        alloc_r = learned.where(enough, fixed, axis=0).reindex(regimes.index).fillna(fixed.iloc[0])
        share = regimes[f"P({r})"] if soft else (regimes["regime"] == r).astype(float)
        w += alloc_r.mul(share, axis=0)
    return w


def vol_scale(unit_return: pd.Series, target_vol: float, ppy: int, cap: float) -> pd.Series:
    """Size each strategy so it targets the same annual volatility.

    Uses realized volatility up to day t, so it is known when the position is set.
    """
    rv = unit_return.rolling(VOL_WINDOW).std() * np.sqrt(ppy)
    return (target_vol / rv).clip(upper=cap).fillna(0.0)


def _trade_log(exposures: pd.DataFrame, prices: pd.Series, threshold: float = 0.05) -> pd.DataFrame:
    """Turn changes in each strategy's position into a readable trade list.

    Only entries, exits and flips are recorded (not daily volatility re-sizing).
    """
    rows = []
    for s in exposures.columns:
        side = np.sign(exposures[s].where(exposures[s].abs() > threshold, 0.0))
        changes = side[side != side.shift(1)].iloc[1:]
        for dt, new in changes.items():
            old = side.shift(1).loc[dt]
            if new == 0:
                action = "Exit long" if old > 0 else "Exit short"
            elif old == 0:
                action = "Enter long" if new > 0 else "Enter short"
            else:
                action = "Flip to long" if new > 0 else "Flip to short"
            rows.append({"Date": dt, "Strategy": s, "Action": action,
                         "Price": prices.loc[dt], "Size": exposures.loc[dt, s]})
    if not rows:
        return pd.DataFrame(columns=["Date", "Strategy", "Action", "Price", "Size"])
    return pd.DataFrame(rows).sort_values("Date", ascending=False).reset_index(drop=True)


def run_backtest(s: Settings, prices: pd.DataFrame | None = None,
                 data_source: str | None = None,
                 warm_regimes: pd.DataFrame | None = None) -> BacktestResult:
    if prices is None:
        prices, data_source = load_prices(s.ticker, s.pair_ticker, s.start, s.end,
                                          crypto=s.asset_class == "Crypto")
    ppy = s.periods_per_year
    a = prices[s.ticker]

    detector = RegimeDetector(n_states=s.n_states, train_window=s.train_window,
                              refit_every=s.refit_every, min_train=s.min_train,
                              periods_per_year=ppy)
    regimes = detector.run(a, warm=warm_regimes)
    idx = regimes.index

    sigs = strategies.run_all(prices, s.ticker, s.pair_ticker, s)

    sized, unit = {}, {}
    for name, df in sigs.items():
        scale = vol_scale(df["unit_return"], s.target_vol, ppy, s.max_leverage)
        sized[name] = (df["position"] * scale).reindex(idx).fillna(0.0)
        unit[name] = df["unit_return"].reindex(idx).fillna(0.0)
    standalone = pd.DataFrame(sized)
    unit = pd.DataFrame(unit)

    cost = s.cost_bps / 1e4

    def pnl(e: pd.DataFrame | pd.Series, u) -> pd.Series:
        e = e if isinstance(e, pd.DataFrame) else e.to_frame()
        u = u if isinstance(u, pd.DataFrame) else u.to_frame()
        gross_ret = (e.shift(1) * u.values).sum(axis=1)
        turnover = e.diff().abs().sum(axis=1)
        return (gross_ret - cost * turnover).iloc[1:]

    solo = pd.DataFrame({n: pnl(standalone[n], unit[n]) for n in STRATS})

    if s.allocation_mode == "Adaptive":
        weights = adaptive_allocation(regimes, solo, s.allocation, s.soft_routing)
    else:
        weights = regime_weights(regimes, s.allocation, s.soft_routing)

    # Final exposures: regime weight x sized position, then cap total gross exposure.
    exp = standalone * weights
    gross = exp.abs().sum(axis=1)
    exp = exp.mul((s.max_leverage / gross).clip(upper=1.0).fillna(1.0), axis=0)

    rets = pd.DataFrame({"Regime Portfolio": pnl(exp, unit)})
    for name in STRATS:  # each strategy run on its own, all the time, for comparison
        rets[f"{name} only"] = solo[name]
    equal = standalone * (1.0 / len(STRATS))
    rets["Equal-weight (no regimes)"] = pnl(equal, unit)
    rets[f"Buy & hold {s.ticker}"] = a.pct_change().reindex(rets.index)

    exposure_lookup = {"Regime Portfolio": exp.abs().sum(axis=1),
                       **{f"{n} only": standalone[n] for n in STRATS},
                       "Equal-weight (no regimes)": equal.abs().sum(axis=1),
                       f"Buy & hold {s.ticker}": pd.Series(1.0, index=idx)}
    table = pd.DataFrame({c: metrics.summarize(rets[c], ppy, exposure_lookup[c])
                          for c in rets.columns}).T

    return BacktestResult(
        settings=s, prices=prices, data_source=data_source or "provided",
        regimes=regimes, regime_summary=detector.summary, signals=sigs,
        weights=weights, exposures=exp, returns=rets, metrics=table,
        trades=_trade_log(exp, a), raw_regimes=detector.raw,
    )


def regime_performance(res: BacktestResult) -> pd.DataFrame:
    """Annualized return of each strategy inside each detected regime.

    This is the evidence behind the allocation table: which strategy actually
    earned money in which regime.
    """
    ppy = res.settings.periods_per_year
    reg = res.regimes["regime"].shift(1).reindex(res.returns.index)  # regime when position was set
    cols = [f"{n} only" for n in STRATS] + [f"Buy & hold {res.settings.ticker}"]
    out = res.returns[cols].groupby(reg).mean() * ppy
    out.columns = [c.replace(" only", "") for c in out.columns]
    return out.reindex([r for r in ["Bull", "Base", "Bear"] if r in out.index])
