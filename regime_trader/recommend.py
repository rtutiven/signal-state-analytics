"""Turn the latest model state into a plain-English recommendation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import STRATS, BacktestResult
from .strategies import STRATEGY_INFO

STANCE = {
    "Bull": ("Go for growth", "Prices are going up smoothly. The system follows the trend and stays invested."),
    "Base": ("Stay cautious", "Prices are moving sideways. The system keeps half of its trend position and holds the rest in cash."),
    "Bear": ("Buy the panic", "Prices are falling and jumpy. The system buys sharp oversold dips with part of the money and keeps the rest in cash."),
}


def _days_in_regime(regimes: pd.Series) -> int:
    last = regimes.iloc[-1]
    flips = regimes[regimes != last]
    if flips.empty:
        return len(regimes)
    return int((regimes.index > flips.index[-1]).sum())


def _strategy_view(name: str, sig: pd.DataFrame, s) -> str:
    row = sig.iloc[-1]
    pos = row["position"]
    if name == "Momentum":
        f, sl = row["sma_fast"], row["sma_slow"]
        if pos > 0:
            return (f"Buying: prices are trending up (the {s.mom_fast}-day average, {f:,.2f}, "
                    f"is above the {s.mom_slow}-day average, {sl:,.2f}).")
        return (f"Sitting out: there's no uptrend right now (the {s.mom_fast}-day average, {f:,.2f}, "
                f"is below the {s.mom_slow}-day average, {sl:,.2f}).")
    if name == "Mean Reversion":
        z = row["zscore"]
        if pos > 0 and z < -s.mr_entry_z:
            return "Buying: the price dropped unusually low, so it looks like it's on sale."
        if pos > 0:
            return "Holding: it bought when the price dipped. It will sell once the price gets back to normal."
        if pos < 0 and z > s.mr_entry_z:
            return "Betting against it: the price jumped unusually high, so it looks overpriced."
        if pos < 0:
            return "Holding a bet against it: the price spiked earlier. It closes once the price gets back to normal."
        return "Sitting out: the price is in its normal range, so there's no deal to take."
    if pos > 0:
        return (f"Trading: {s.ticker} fell behind {s.pair_ticker}, so it's betting on {s.ticker} "
                f"and against {s.pair_ticker} until they catch up.")
    if pos < 0:
        return (f"Trading: {s.ticker} got ahead of {s.pair_ticker}, so it's betting on {s.pair_ticker} "
                f"and against {s.ticker} until they catch up.")
    return f"Sitting out: {s.ticker} and {s.pair_ticker} are moving together normally."


def net_positions(res: BacktestResult) -> dict[str, float]:
    """Today's target exposure to each asset as a fraction of the portfolio."""
    s = res.settings
    e = res.exposures.iloc[-1]
    beta = res.signals["Pairs"]["beta"].iloc[-1]
    beta = 0.0 if not np.isfinite(beta) else beta
    pair_a = e["Pairs"] / (1 + abs(beta))
    pair_b = -e["Pairs"] * beta / (1 + abs(beta))
    main = e["Momentum"] + e["Mean Reversion"] + pair_a
    gross = abs(main) + abs(pair_b)
    return {s.ticker: float(main), s.pair_ticker: float(pair_b),
            "Cash": float(max(0.0, 1.0 - gross))}


def build(res: BacktestResult) -> dict:
    s = res.settings
    reg = res.regimes
    last = reg.iloc[-1]
    regime = last["regime"]
    stance, story = STANCE[regime]
    probs = {c[2:-1]: float(last[c]) for c in reg.columns if c.startswith("P(")}

    tm = res.regime_summary.transitions
    next_day = tm.loc[regime].to_dict() if regime in tm.index else {}
    stay = next_day.get(regime, np.nan)

    close = res.prices[s.ticker]
    ret = close.pct_change()
    vol_now = ret.tail(20).std() * np.sqrt(s.periods_per_year)
    vol_typ = ret.std() * np.sqrt(s.periods_per_year)
    off_high = close.iloc[-1] / close.tail(s.periods_per_year).max() - 1

    w = res.weights.iloc[-1]
    views = []
    for n in STRATS:
        views.append({
            "Strategy": n,
            "Built for": STRATEGY_INFO[n]["regime"],
            "Capital share": float(w[n]),
            "Signal": _strategy_view(n, res.signals[n], s),
            "Exposure": float(res.exposures.iloc[-1][n]),
        })

    pos = net_positions(res)
    actions = []
    for asset in (s.ticker, s.pair_ticker):
        x = pos[asset]
        if abs(x) < 0.01:
            continue
        verb = "Own" if x > 0 else "Bet against (short)"
        actions.append(f"{verb} {asset} with {abs(x):.0%} of the money")
    actions.append(f"Keep {pos['Cash']:.0%} of the money in cash")

    risks = []
    if vol_now > 1.3 * vol_typ:
        risks.append(f"Prices are jumping around more than usual ({vol_now:.0%} vs. a normal {vol_typ:.0%} per year).")
    elif vol_now < 0.7 * vol_typ:
        risks.append(f"Prices are unusually calm ({vol_now:.0%} vs. a normal {vol_typ:.0%} per year). Calm periods can end suddenly.")
    if off_high < -0.2:
        risks.append(f"{s.ticker} is down {abs(off_high):.0%} from its highest price this past year.")
    if last["confidence"] < 0.6:
        risks.append(f"The model isn't very sure ({last['confidence']:.0%}). The mood could flip soon.")
    days = _days_in_regime(reg["regime"])
    typical = res.regime_summary.stats.loc[regime, "Typical length (days)"] if regime in res.regime_summary.stats.index else np.nan
    if np.isfinite(typical) and days > 1.5 * typical:
        risks.append(f"This {regime} mood has lasted {days} days, longer than the usual {typical:.0f}. A change may be coming.")
    if not risks:
        risks.append("Nothing unusual right now.")

    alt = max(((r, p) for r, p in probs.items() if r != regime), key=lambda kv: kv[1], default=(None, 0))

    return {
        "date": reg.index[-1],
        "price": float(close.iloc[-1]),
        "regime": regime,
        "confidence": float(last["confidence"]),
        "probs": probs,
        "stance": stance,
        "story": story,
        "days_in_regime": days,
        "stay_prob": float(stay) if np.isfinite(stay) else None,
        "next_day": next_day,
        "views": views,
        "positions": pos,
        "actions": actions,
        "risks": risks,
        "watch": (f"If the market starts looking more {alt[0]} than {regime}, the plan changes. "
                  f"Right now the chance of {alt[0]} is {alt[1]:.0%}.") if alt[0] else "",
        "vol_now": float(vol_now),
        "vol_typical": float(vol_typ),
    }
