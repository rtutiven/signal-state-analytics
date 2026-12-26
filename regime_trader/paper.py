"""Paper trading: a simulated account that rebalances to the model's target.

No real money and no broker connection. The account is saved as a JSON file
so it persists between runs, and you can track how the live signals perform
going forward (the real out-of-sample test).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path

import pandas as pd

ACCOUNTS_DIR = Path(__file__).resolve().parent.parent / "paper_trading"


@dataclass
class PaperAccount:
    name: str
    starting_cash: float = 10_000.0
    cash: float = 10_000.0
    shares: dict = field(default_factory=dict)
    trades: list = field(default_factory=list)
    equity_log: list = field(default_factory=list)
    cost_bps: float = 5.0
    auto_record: bool = False
    created: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @property
    def path(self) -> Path:
        return ACCOUNTS_DIR / f"{self.name}.json"

    @classmethod
    def load(cls, name: str, starting_cash: float = 10_000.0) -> "PaperAccount":
        p = ACCOUNTS_DIR / f"{name}.json"
        if p.exists():
            raw = json.loads(p.read_text())
            known = {f.name for f in fields(cls)}
            acct = cls(**{k: v for k, v in raw.items() if k in known})
            acct._repair_legacy_cash()
            return acct
        return cls(name=name, starting_cash=starting_cash, cash=starting_cash)

    def _repair_legacy_cash(self) -> None:
        # Older versions could leave cash a few dollars negative (the fee was
        # paid on top of a 100% purchase). Treat that as a rounding artifact.
        if -50 < self.cash < 0:
            self.cash = 0.0

    def save(self) -> None:
        ACCOUNTS_DIR.mkdir(exist_ok=True)
        self.path.write_text(json.dumps(asdict(self), indent=2, default=str))

    def reset(self) -> None:
        self.cash = self.starting_cash
        self.shares, self.trades, self.equity_log = {}, [], []
        self.created = datetime.now().isoformat(timespec="seconds")
        self.save()

    @property
    def last_recorded(self) -> str | None:
        return self.equity_log[-1]["date"] if self.equity_log else None

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + sum(q * prices[t] for t, q in self.shares.items() if t in prices)

    def rebalance(self, targets: dict[str, float], prices: dict[str, float],
                  as_of: str, min_trade_frac: float = 0.01) -> list[dict]:
        """Trade to hold ``targets[ticker]`` x equity in each asset (negative = short).

        Targets are sized on equity minus a fee buffer, so a 100% target never
        pushes cash below zero once the trading fee is paid.
        """
        cost = self.cost_bps / 1e4
        eq = self.equity(prices)
        base = eq * (1 - cost)
        made = []
        for tk, frac in targets.items():
            if tk == "Cash" or tk not in prices:
                continue
            px = prices[tk]
            want = frac * base / px
            have = self.shares.get(tk, 0.0)
            delta = want - have
            if abs(delta * px) < min_trade_frac * eq:
                continue
            fee = abs(delta * px) * cost
            self.cash -= delta * px + fee
            self.shares[tk] = want
            t = {"date": as_of, "ticker": tk, "side": "BUY" if delta > 0 else "SELL",
                 "shares": abs(delta), "price": px, "fee": fee,
                 "recorded_at": datetime.now().isoformat(timespec="seconds")}
            self.trades.append(t)
            made.append(t)
        self.shares = {k: v for k, v in self.shares.items() if abs(v) > 1e-9}
        self.equity_log = [e for e in self.equity_log if e["date"] != as_of]
        self.equity_log.append({"date": as_of, "equity": round(self.equity(prices), 2)})
        self.save()
        return made

    def equity_curve(self, closes: pd.DataFrame, live: dict[str, float] | None = None) -> pd.Series:
        """Daily account value since the first trade, rebuilt from the trade log.

        Holdings are carried between trades and marked to each day's close;
        ``live`` prices, if given, add a final point for right now.
        """
        if not self.trades:
            return pd.Series(dtype=float)
        trades = sorted(self.trades, key=lambda t: (t["date"], t["recorded_at"]))
        start = pd.Timestamp(trades[0]["date"])
        days = closes.index[closes.index >= start]
        cash, held = self.starting_cash, {}
        i, out = 0, {}
        for d in days:
            while i < len(trades) and pd.Timestamp(trades[i]["date"]) <= d:
                t = trades[i]
                q = t["shares"] if t["side"] == "BUY" else -t["shares"]
                cash -= q * t["price"] + t["fee"]
                held[t["ticker"]] = held.get(t["ticker"], 0.0) + q
                i += 1
            value = cash + sum(q * closes.loc[d, tk] for tk, q in held.items() if tk in closes.columns)
            out[d] = value
        curve = pd.Series(out, dtype=float)
        if live:
            now = pd.Timestamp(datetime.now()).floor("min")
            if curve.empty or now > curve.index[-1]:
                curve.loc[now] = self.equity(live)
        return curve
