"""Tests for correctness, with a focus on look-ahead bias.

The most important property of a backtest is that decisions on day t can only
depend on data up to day t. These tests change prices *after* a cutoff date
and check that nothing before the cutoff changes.
"""

import logging
import warnings

import numpy as np
import pandas as pd
import pytest

from regime_trader import metrics, strategies
from regime_trader.backtest import run_backtest
from regime_trader.config import Settings
from regime_trader.data import synthetic_close
from regime_trader.paper import PaperAccount
from regime_trader.regime import RegimeDetector

warnings.filterwarnings("ignore")
logging.getLogger("hmmlearn").setLevel(logging.ERROR)

FAST = dict(n_states=3, train_window=300, refit_every=50, min_train=300)


@pytest.fixture(scope="module")
def prices():
    a = synthetic_close("TEST_A", "2018-01-01", "2021-06-30")
    b = synthetic_close("TEST_B", "2018-01-01", "2021-06-30", partner_of=a)
    return pd.concat({"A": a, "B": b}, axis=1).dropna()


def _shock_after(df: pd.DataFrame, cutoff: pd.Timestamp, factor: float = 1.5) -> pd.DataFrame:
    """Same history up to the cutoff, wildly different future after it."""
    out = df.copy()
    rng = np.random.default_rng(0)
    after = out.index > cutoff
    noise = np.exp(np.cumsum(rng.normal(0, 0.04, (after.sum(), out.shape[1])), axis=0))
    out.loc[after] = out.loc[after].values * noise * factor
    return out


def test_regimes_do_not_look_ahead(prices):
    cutoff = prices.index[600]
    r1 = RegimeDetector(**FAST).run(prices["A"])
    r2 = RegimeDetector(**FAST).run(_shock_after(prices, cutoff)["A"])
    common = r1.index[r1.index <= cutoff]
    assert len(common) > 100
    pd.testing.assert_frame_equal(r1.loc[common], r2.loc[common])


def test_strategy_signals_do_not_look_ahead(prices):
    cutoff = prices.index[500]
    shocked = _shock_after(prices, cutoff)
    pairs = [
        (strategies.momentum(prices["A"]), strategies.momentum(shocked["A"])),
        (strategies.mean_reversion(prices["A"]), strategies.mean_reversion(shocked["A"])),
        (strategies.pairs(prices["A"], prices["B"]), strategies.pairs(shocked["A"], shocked["B"])),
    ]
    for clean, dirty in pairs:
        np.testing.assert_allclose(clean.loc[:cutoff, "position"], dirty.loc[:cutoff, "position"])


def test_full_backtest_does_not_look_ahead(prices):
    s = Settings(ticker="A", pair_ticker="B", **FAST)
    cutoff = prices.index[650]
    r1 = run_backtest(s, prices=prices)
    r2 = run_backtest(s, prices=_shock_after(prices, cutoff))
    idx = r1.exposures.index[r1.exposures.index <= cutoff]
    pd.testing.assert_frame_equal(r1.exposures.loc[idx], r2.exposures.loc[idx])
    ridx = r1.returns.index[r1.returns.index <= cutoff]
    pd.testing.assert_series_equal(r1.returns.loc[ridx, "Regime Portfolio"],
                                   r2.returns.loc[ridx, "Regime Portfolio"])


def test_adaptive_allocation_does_not_look_ahead(prices):
    s = Settings(ticker="A", pair_ticker="B", allocation_mode="Adaptive", **FAST)
    cutoff = prices.index[700]
    w1 = run_backtest(s, prices=prices).weights
    w2 = run_backtest(s, prices=_shock_after(prices, cutoff)).weights
    idx = w1.index[w1.index <= cutoff]
    pd.testing.assert_frame_equal(w1.loc[idx], w2.loc[idx])


def test_positions_trade_on_next_day(prices):
    """Return on day t must equal yesterday's exposure x today's move, minus costs."""
    s = Settings(ticker="A", pair_ticker="B", cost_bps=0.0, **FAST)
    res = run_backtest(s, prices=prices)
    e = res.exposures
    unit = pd.DataFrame({n: res.signals[n]["unit_return"].reindex(e.index) for n in e.columns}).fillna(0)
    expected = (e.shift(1) * unit).sum(axis=1).iloc[1:]
    pd.testing.assert_series_equal(res.returns["Regime Portfolio"], expected, check_names=False)


def test_costs_reduce_returns(prices):
    base = dict(ticker="A", pair_ticker="B", **FAST)
    free = run_backtest(Settings(cost_bps=0, **base), prices=prices).returns["Regime Portfolio"]
    costly = run_backtest(Settings(cost_bps=20, **base), prices=prices).returns["Regime Portfolio"]
    assert costly.sum() < free.sum()


def test_exposure_never_exceeds_leverage_cap(prices):
    res = run_backtest(Settings(ticker="A", pair_ticker="B", max_leverage=1.0, **FAST), prices=prices)
    assert res.exposures.abs().sum(axis=1).max() <= 1.0 + 1e-9


def test_regime_detector_beats_chance():
    """On data with known regimes, the walk-forward labels should beat random guessing (33%)."""
    rng = np.random.default_rng(1)
    mu = np.array([0.0009, 0.0001, -0.0015])
    sig = np.array([0.008, 0.012, 0.024])
    P = np.array([[0.985, 0.012, 0.003], [0.015, 0.975, 0.010], [0.010, 0.030, 0.960]])
    s, states, rets = 0, [], []
    for _ in range(2500):
        s = rng.choice(3, p=P[s])
        states.append(s)
        rets.append(rng.normal(mu[s], sig[s]))
    idx = pd.bdate_range("2012-01-02", periods=len(rets))
    close = pd.Series(100 * np.exp(np.cumsum(rets)), idx)
    truth = pd.Series(np.array(["Bull", "Base", "Bear"])[states], idx)
    r = RegimeDetector().run(close)
    acc = (r["regime"] == truth.reindex(r.index)).mean()
    assert acc > 0.5, acc


def test_pairs_recovers_hedge_ratio():
    rng = np.random.default_rng(3)
    n = 600
    lb = np.cumsum(rng.normal(0, 0.01, n)) + np.log(100)
    la = 0.8 * lb + rng.normal(0, 0.002, n) + 1.0
    idx = pd.bdate_range("2020-01-01", periods=n)
    sig = strategies.pairs(pd.Series(np.exp(la), idx), pd.Series(np.exp(lb), idx), lookback=120)
    assert abs(sig["beta"].iloc[-1] - 0.8) < 0.1


def test_metrics_known_values():
    r = pd.Series([0.01, -0.01] * 126)
    m = metrics.summarize(r, 252)
    assert m["Sharpe"] == pytest.approx(0.0, abs=1e-9)
    dd = metrics.drawdown(pd.Series([0.1, -0.5, 0.2]))
    assert dd.min() == pytest.approx(-0.5)


def test_paper_account_rebalance(tmp_path, monkeypatch):
    import regime_trader.paper as paper
    monkeypatch.setattr(paper, "ACCOUNTS_DIR", tmp_path)
    acct = PaperAccount(name="t", starting_cash=10_000, cash=10_000, cost_bps=0)
    acct.rebalance({"A": 0.6, "B": -0.2, "Cash": 0.2}, {"A": 100.0, "B": 50.0}, "2024-01-02")
    assert acct.shares["A"] == pytest.approx(60)
    assert acct.shares["B"] == pytest.approx(-40)
    assert acct.equity({"A": 100.0, "B": 50.0}) == pytest.approx(10_000)
    # A rises 10%: long 60 shares gains $600
    assert acct.equity({"A": 110.0, "B": 50.0}) == pytest.approx(10_600)
    reloaded = PaperAccount.load("t")
    assert reloaded.shares == acct.shares


def test_paper_full_investment_never_goes_negative(tmp_path, monkeypatch):
    import regime_trader.paper as paper
    monkeypatch.setattr(paper, "ACCOUNTS_DIR", tmp_path)
    acct = PaperAccount(name="fee", starting_cash=10_000, cash=10_000, cost_bps=5)
    acct.rebalance({"A": 1.0, "Cash": 0.0}, {"A": 778.06}, "2026-10-13")
    assert acct.cash >= 0
    assert acct.equity({"A": 778.06}) == pytest.approx(10_000 - acct.trades[0]["fee"])


def test_paper_equity_curve_matches_holdings(tmp_path, monkeypatch):
    import regime_trader.paper as paper
    monkeypatch.setattr(paper, "ACCOUNTS_DIR", tmp_path)
    idx = pd.bdate_range("2026-01-05", periods=5)
    closes = pd.DataFrame({"A": [100, 102, 101, 105, 110.0], "B": [50.0] * 5}, index=idx)
    acct = PaperAccount(name="curve", starting_cash=10_000, cash=10_000, cost_bps=0)
    acct.rebalance({"A": 0.5}, {"A": 100.0, "B": 50.0}, "2026-01-05")
    acct.rebalance({"A": 1.0}, {"A": 101.0, "B": 50.0}, "2026-01-07")
    curve = acct.equity_curve(closes)
    assert curve.iloc[0] == pytest.approx(10_000)
    assert curve.iloc[-1] == pytest.approx(acct.equity({"A": 110.0, "B": 50.0}))
    # With a live price, a final "now" point is added at that price
    live_curve = acct.equity_curve(closes, {"A": 111.0, "B": 50.0})
    assert live_curve.iloc[-1] == pytest.approx(acct.equity({"A": 111.0, "B": 50.0}))


def test_paper_repairs_old_negative_cash(tmp_path, monkeypatch):
    import json
    import regime_trader.paper as paper
    monkeypatch.setattr(paper, "ACCOUNTS_DIR", tmp_path)
    (tmp_path / "old.json").write_text(json.dumps({"name": "old", "cash": -5.0, "shares": {"SPY": 12.85},
                                                   "trades": [], "equity_log": [], "unknown_field": 1}))
    acct = PaperAccount.load("old")
    assert acct.cash == 0.0


def test_market_status():
    from datetime import datetime
    from regime_trader.live import NY, market_status
    assert market_status("Crypto")[0] is True
    assert market_status("ETFs", datetime(2026, 10, 13, 11, 0, tzinfo=NY))[0] is True   # Tuesday 11am
    assert market_status("ETFs", datetime(2026, 10, 13, 17, 0, tzinfo=NY))[0] is False  # after close
    assert market_status("ETFs", datetime(2026, 10, 17, 11, 0, tzinfo=NY))[0] is False  # Saturday


def test_quote_falls_back_to_last_close(monkeypatch):
    import regime_trader.live as live
    monkeypatch.setattr(live, "intraday", lambda t, interval="5m": pd.Series(dtype=float))
    daily = pd.Series([100.0, 102.0], index=pd.bdate_range("2026-01-05", periods=2))
    q = live.quote("X", daily)
    assert q["source"] == "last close" and q["price"] == 102.0
    assert q["change"] == pytest.approx(0.02)


def test_warm_start_matches_cold_run(prices):
    """Reusing saved blocks from a shorter history must give the same regimes as
    retraining everything, so the fast path can't change any result."""
    a = prices["A"]
    full = RegimeDetector(**FAST).run(a)
    earlier = RegimeDetector(**FAST)
    earlier.run(a.iloc[:-80])
    warm = RegimeDetector(**FAST).run(a, warm=earlier.raw)
    cols = [c for c in full.columns if c.startswith("P(")]
    assert np.allclose(full[cols].values, warm[cols].values, atol=1e-9)
