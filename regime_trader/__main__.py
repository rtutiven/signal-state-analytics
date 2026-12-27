"""Command-line interface.

Examples:
    python -m regime_trader backtest --ticker SPY --pair QQQ
    python -m regime_trader recommend --ticker BTC-USD --pair ETH-USD
    python -m regime_trader paper --ticker SPY --pair QQQ     # record today's paper trade
    python -m regime_trader snapshot --ticker SPY              # save warm-start file to commit
"""

from __future__ import annotations

import argparse
import logging
import warnings

from .backtest import regime_performance, run_backtest
from .config import Settings, asset_class_of, default_pair
from .metrics import format_table


def _settings(a) -> Settings:
    pair = a.pair or default_pair(a.ticker)
    return Settings(ticker=a.ticker.upper(), pair_ticker=pair.upper(), start=a.start,
                    asset_class=asset_class_of(a.ticker.upper()), allocation_mode=a.mode,
                    cost_bps=a.cost_bps, target_vol=a.target_vol)


def main() -> None:
    warnings.filterwarnings("ignore")
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    p = argparse.ArgumentParser(prog="regime_trader", description="Signal & State Analytics: regime-switching trading system")
    p.add_argument("command", choices=["backtest", "recommend", "paper", "snapshot"])
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--pair", default=None, help="pair partner for pairs trading")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--mode", default="Rule-based", choices=["Rule-based", "Adaptive"])
    p.add_argument("--cost-bps", type=float, default=5.0)
    p.add_argument("--target-vol", type=float, default=0.15)
    a = p.parse_args()

    from . import warmstart
    st_ = _settings(a)
    res = run_backtest(st_, warm_regimes=None if a.command == "snapshot" else warmstart.load(st_))
    warmstart.save(st_, res.raw_regimes)
    s = res.settings
    if a.command == "snapshot":
        warmstart.save(s, res.raw_regimes, folder=warmstart.SNAPSHOT_DIR)
        print(f"Saved snapshot/{warmstart.key(s)}.csv through {res.raw_regimes.index[-1]:%Y-%m-%d}. Commit it.")
        return
    print(f"\n{s.ticker} vs {s.pair_ticker} | data: {res.data_source} | "
          f"{res.regimes.index[0]:%Y-%m-%d} to {res.regimes.index[-1]:%Y-%m-%d}\n")

    if a.command == "backtest":
        print(format_table(res.metrics).to_string())
        print("\nAnnualized return by regime:")
        print((regime_performance(res) * 100).round(1).astype(str).add("%").to_string())
        return

    from . import recommend
    rec = recommend.build(res)
    print(f"Regime: {rec['regime']} ({rec['confidence']:.0%} confidence) -> {rec['stance']}")
    print(rec["story"])
    print("\nSuggested portfolio:")
    for line in rec["actions"]:
        print(f"  - {line}")
    print("\nStrategy signals:")
    for v in rec["views"]:
        print(f"  {v['Strategy']:<15} capital {v['Capital share']:>4.0%} | {v['Signal']}")
    print("\nRisk check:")
    for r in rec["risks"]:
        print(f"  - {r}")

    if a.command == "paper":
        if "demo" in res.data_source:
            print("\nPaper trading needs real prices. Check your internet connection.")
            return
        from .paper import PaperAccount
        acct = PaperAccount.load(f"{s.ticker}_{s.pair_ticker}_{s.allocation_mode}".replace("-", ""))
        acct.cost_bps = s.cost_bps
        px = {t: float(res.prices[t].iloc[-1]) for t in res.prices.columns}
        made = acct.rebalance(rec["positions"], px, str(rec["date"].date()))
        print(f"\nPaper account: {len(made)} trade(s). Value ${acct.equity(px):,.2f} "
              f"({acct.equity(px) / acct.starting_cash - 1:+.2%} since start).")


if __name__ == "__main__":
    main()
