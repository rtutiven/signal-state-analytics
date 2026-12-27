# Signal & State Analytics

![Dashboard](docs/dashboard.png)

A regime-switching algorithmic trading system for **stocks, ETFs and crypto**.

A **Hidden Markov Model** reads the market's returns and volatility and classifies each day as
**Bull** (calm uptrend), **Base** (sideways) or **Bear** (volatile selloff). A router then puts
capital into the strategy built for that regime:

| Regime | Strategy | Idea |
|---|---|---|
| 🟢 Bull | **Momentum** (100%) | Ride the trend: 20-day vs 100-day moving-average crossover |
| 🟡 Base | **Momentum** (50%) + cash | Keep half the trend position while the market goes nowhere |
| 🔴 Bear | **Mean reversion** (70%) + cash | Buy sharp oversold dips (z-score), which tend to snap back in selloffs |

**Pairs trading** (market-neutral stat-arb with a rolling hedge ratio) is still built in, but it's off by default
because it lost money in every regime on SPY/QQQ. Turn it on in the allocation settings or let Adaptive mode decide.

Everything is shown in an interactive **Streamlit dashboard** with a beginner tutorial, a
plain-English recommendation, a "📘 What am I looking at?" explanation under every chart,
a full backtest and a paper-trading account.

## Features

- **Walk-forward HMM regime detection.** Retrained every quarter on the trailing 3 years and
  labeled with the forward filter, so there is no look-ahead bias.
- **Two allocation modes.** *Rule-based* (editable mix per regime) or *Adaptive* (learns from
  earlier history which strategy actually worked in each regime).
- **Soft routing.** Blends allocations by regime probability instead of hard switching.
- **Volatility-targeted sizing** and a gross-exposure cap (no leverage by default).
- **Realistic backtest**: next-day execution, transaction costs, comparison against buy & hold,
  each strategy alone, and an equal-weight "no regimes" baseline.
- **Metrics**: CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, win rate, time in market,
  and a strategy-by-regime performance heatmap.
- **Recommendation engine**: current regime and confidence, stance, target portfolio, each
  strategy's signal in plain English, risk checks and what would change the call.
- **Paper trading**: a simulated $10,000 account that trades at live prices, is valued in real time,
  charts its growth against buy & hold, can auto-record once a day, and is saved between sessions.
- **Live market data**: a price strip and an intraday chart that refresh every 30 seconds, market
  open/closed status, and a live "Now" point on the regime chart. Daily data and the regime model
  refresh automatically each day. Signals intentionally change only once per day, at the close.
- **Any Yahoo Finance ticker**: ETFs (SPY, QQQ, GLD…), stocks (AAPL, NVDA, KO…), crypto (BTC-USD, ETH-USD, SOL-USD…).
- **Works offline** with built-in demo data if prices can't be downloaded.
- **Test suite** that proves future prices never change past signals.

## Results

Backtest on SPY (pair partner QQQ), January 2017 to December 2026, next-day execution, 5 bps per trade, no leverage.

| | CAGR | Sharpe | Max drawdown | Calmar |
|---|---|---|---|---|
| **Signal & State (v1.1 default)** | **6.4%** | **0.78** | **-11.5%** | **0.56** |
| Signal & State (Adaptive) | 6.2% | 0.66 | -15.5% | 0.40 |
| Signal & State (v1.0 rules) | 1.4% | 0.21 | -21.6% | 0.06 |
| Momentum only | 7.8% | 0.78 | -17.5% | 0.44 |
| Buy & hold SPY | 14.5% | 0.83 | -33.7% | 0.43 |

![Backtest](docs/backtest.png)

**What I learned**

- **It doesn't beat buy & hold on return.** Sitting in SPY for a decade of mostly rising markets is very hard to beat.
- **It cuts risk a lot.** The worst drop is about a third of buy & hold's (-11.5% vs -33.7%), and it has the best
  return-per-drawdown (Calmar) of anything tested.
- **The first version had the strategies in the wrong moods.** The strategy-by-regime table showed mean reversion
  lost money in sideways markets but earned +9.5% a year in Bear markets, and pairs trading lost money everywhere.
  Moving mean reversion to Bear and dropping pairs took the Sharpe from 0.21 to 0.78.
- **Be skeptical of that fix.** I chose the new mix after looking at this same data, so it's partly in-sample.
  It held up in both halves (Sharpe 0.96 in 2017–21, 0.59 in 2022–26), but the honest out-of-sample tests are
  Adaptive mode, which only learns from the past, and the paper-trading account.

## Quick start

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate       # macOS / Linux
# .venv\Scripts\activate        # Windows

# 2. Install
pip install -r requirements.txt

# 3. Launch the dashboard
streamlit run app.py
```

The dashboard opens in your browser at http://localhost:8501. On a Mac you can also double-click
`Signal & State Analytics.command`, which sets everything up the first time. Start with the **👋 Start here** tab.

### Command line

```bash
python -m regime_trader backtest  --ticker SPY --pair QQQ
python -m regime_trader recommend --ticker BTC-USD --pair ETH-USD
python -m regime_trader paper     --ticker SPY --pair QQQ   # record today's paper trade
python -m regime_trader backtest  --ticker NVDA --mode Adaptive
```

### Tests

```bash
pytest
```

## Project structure

```
signal-state-analytics/
├── app.py                    # Streamlit dashboard (7 tabs, dark terminal theme)
├── regime_trader/
│   ├── config.py             # asset universes, pair partners, default settings
│   ├── data.py               # Yahoo Finance download, CSV cache, offline demo data
│   ├── regime.py             # walk-forward Gaussian HMM + forward filter
│   ├── warmstart.py          # reuses finished walk-forward blocks so refreshes are fast
│   ├── strategies.py         # momentum, mean reversion, pairs trading
│   ├── backtest.py           # regime router, vol targeting, costs, benchmarks
│   ├── metrics.py            # Sharpe, Sortino, drawdown, Calmar...
│   ├── recommend.py          # plain-English recommendation
│   ├── paper.py              # persistent paper-trading account
│   ├── charts.py             # Plotly figures
│   └── __main__.py           # command-line interface
├── snapshot/                 # saved regime blocks so the hosted demo loads in seconds
└── tests/test_system.py      # look-ahead, execution timing, costs, sizing, paper account
```

## How it works

1. **Features.** Daily log return, 10-day realized volatility and 10-day cumulative return.
2. **Regime model.** A 3-state Gaussian HMM with full covariance. States are named by a
   trend-minus-volatility score (calm uptrend = Bull, volatile selloff = Bear).
3. **Walk-forward.** Every 63 trading days, refit on the previous 756 days (features standardized
   with that window's statistics only), then label the next 63 days with the forward algorithm,
   which uses only past and present observations. A short exponential average of the filtered
   probabilities reduces regime flip-flopping. On simulated data with known regimes, out-of-sample
   accuracy is about 65% (chance is 33%).
   Finished blocks never change once their quarter is over, so they're saved and reused
   (`snapshot/`, `data_cache/`); a daily refresh only refits the newest block. A test checks that
   this gives exactly the same regimes as retraining from scratch.
4. **Routing.** Regime probabilities × allocation table, or the adaptive allocation learned from past
   regimes (risk-adjusted return of each strategy on earlier days in each regime).
5. **Sizing.** Each strategy targets 15% annualized volatility from trailing 20-day realized
   volatility; total gross exposure is capped at 100%.
6. **Execution.** The position decided at the close of day *t* earns the return of day *t+1*. Every
   change in position pays the trading cost.

## Limitations

- Regimes are recognized after they begin, so the model lags at turning points.
- Fills are assumed at the closing price; short borrow fees aren't modeled.
- The default allocation was chosen after studying SPY/QQQ history, so its backtest is partly in-sample.
- Tested mainly on SPY/QQQ; other assets may behave differently.
- Backtest results are not a guarantee of future performance. Use paper trading as the real
  out-of-sample test.

*Educational project, not financial advice.*
