"""Asset universes and default settings."""

from dataclasses import dataclass, field

# Each asset has a default pair partner used by the pairs-trading strategy.
UNIVERSES = {
    "ETFs": {
        "SPY": ("S&P 500 ETF", "QQQ"),
        "QQQ": ("Nasdaq-100 ETF", "SPY"),
        "IWM": ("Russell 2000 ETF", "SPY"),
        "DIA": ("Dow Jones ETF", "SPY"),
        "GLD": ("Gold ETF", "SLV"),
        "TLT": ("20+ Year Treasury ETF", "IEF"),
        "XLE": ("Energy Sector ETF", "XOP"),
    },
    "Stocks": {
        "AAPL": ("Apple", "MSFT"),
        "MSFT": ("Microsoft", "AAPL"),
        "NVDA": ("NVIDIA", "AMD"),
        "JPM": ("JPMorgan Chase", "BAC"),
        "KO": ("Coca-Cola", "PEP"),
        "XOM": ("Exxon Mobil", "CVX"),
        "AMZN": ("Amazon", "GOOGL"),
    },
    "Crypto": {
        "BTC-USD": ("Bitcoin", "ETH-USD"),
        "ETH-USD": ("Ethereum", "BTC-USD"),
        "SOL-USD": ("Solana", "ETH-USD"),
        "BNB-USD": ("BNB", "ETH-USD"),
    },
}

# Crypto trades every day of the year; stocks and ETFs trade ~252 days.
PERIODS_PER_YEAR = {"ETFs": 252, "Stocks": 252, "Crypto": 365}

REGIMES = ["Bull", "Base", "Bear"]
REGIME_COLORS = {"Bull": "#4ADE80", "Base": "#F5C451", "Bear": "#F87171"}

# How much of the portfolio each strategy gets in each regime.
# Rows must sum to <= 1; whatever is left over sits in cash.
DEFAULT_ALLOCATION = {
    # v1.1: mean reversion moved from Base to Bear after the strategy-by-regime
    # table showed it only made money in Bear markets (see README, Results).
    "Bull": {"Momentum": 1.0, "Mean Reversion": 0.0, "Pairs": 0.0},
    "Base": {"Momentum": 0.5, "Mean Reversion": 0.0, "Pairs": 0.0},
    "Bear": {"Momentum": 0.0, "Mean Reversion": 0.7, "Pairs": 0.0},
}


def asset_class_of(ticker: str) -> str:
    for cls, assets in UNIVERSES.items():
        if ticker in assets:
            return cls
    return "Crypto" if ticker.upper().endswith("-USD") else "Stocks"


def default_pair(ticker: str) -> str:
    for assets in UNIVERSES.values():
        if ticker in assets:
            return assets[ticker][1]
    return "SPY"


@dataclass
class Settings:
    ticker: str = "SPY"
    pair_ticker: str = "QQQ"
    start: str = "2015-01-01"
    end: str | None = None
    asset_class: str = "ETFs"

    # Regime model
    n_states: int = 3
    train_window: int = 756      # ~3 years of daily bars used to fit the HMM
    refit_every: int = 63        # refit roughly every quarter
    min_train: int = 504         # need ~2 years before the first prediction

    # Strategies
    mom_fast: int = 20
    mom_slow: int = 100
    mr_lookback: int = 20
    mr_entry_z: float = 1.0
    mr_exit_z: float = 0.0
    pairs_lookback: int = 60
    pairs_entry_z: float = 2.0
    pairs_exit_z: float = 0.5

    # Portfolio
    cost_bps: float = 5.0        # one-way cost per unit of turnover, in basis points
    target_vol: float = 0.15     # annualized volatility target
    max_leverage: float = 1.0
    soft_routing: bool = True    # blend strategies by regime probability
    allocation_mode: str = "Rule-based"  # or "Adaptive": learn the mix from past regimes
    allow_short: bool = True     # let mean reversion short; pairs is always long/short
    allocation: dict = field(default_factory=lambda: {k: dict(v) for k, v in DEFAULT_ALLOCATION.items()})

    @property
    def periods_per_year(self) -> int:
        return PERIODS_PER_YEAR.get(self.asset_class, 252)
