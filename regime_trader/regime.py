"""Market regime detection with a walk-forward Gaussian Hidden Markov Model.

The key design rule: the regime assigned to day t only uses information
available at the close of day t. To guarantee that we

1. refit the HMM on a trailing window that ends *before* the days it labels,
2. standardize features with statistics from that training window only, and
3. label days with the forward (filtering) algorithm instead of
   ``model.predict``, which runs forward-backward and would peek at the future.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import multivariate_normal

FEATURES = ["ret", "vol", "trend"]
FEATURE_WINDOW = 10  # tested 10 vs 20 days: 10 reacts faster to regime changes


def make_features(close: pd.Series, window: int = FEATURE_WINDOW) -> pd.DataFrame:
    """Daily log return, short-window realized volatility and trend. All causal:
    the value on day t only uses prices up to and including day t."""
    ret = np.log(close).diff()
    feats = pd.DataFrame({
        "ret": ret,
        "vol": ret.rolling(window).std(),
        "trend": ret.rolling(window).sum(),
    })
    return feats.dropna()


def _log_emissions(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    covs = model.covars_
    return np.column_stack([
        multivariate_normal.logpdf(X, mean=model.means_[k], cov=covs[k], allow_singular=True)
        for k in range(model.n_components)
    ])


def forward_filter(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    """P(state_t | x_1..x_t) for every t. Uses only past and present observations."""
    log_b = _log_emissions(model, X)
    # Scale each row so exp() never underflows; scaling cancels when we normalize.
    b = np.exp(log_b - log_b.max(axis=1, keepdims=True))
    A = model.transmat_
    out = np.empty_like(b)
    alpha = model.startprob_ * b[0]
    out[0] = alpha / alpha.sum()
    for t in range(1, len(X)):
        alpha = (out[t - 1] @ A) * b[t]
        s = alpha.sum()
        out[t] = alpha / s if s > 0 else np.full(len(alpha), 1.0 / len(alpha))
    return out


def _label_states(model: GaussianHMM, n_states: int) -> dict[int, str]:
    """Name states by a trend-minus-risk score: best = Bull, worst = Bear.

    Average daily return alone is too noisy to tell regimes apart. Using the
    state's short-term trend minus its volatility (both already in z-score units)
    matches how markets behave: calm uptrends are Bull, high-volatility
    selloffs are Bear, and everything in between is Base.
    """
    i_vol, i_trend = FEATURES.index("vol"), FEATURES.index("trend")
    score = model.means_[:, i_trend] - model.means_[:, i_vol]
    order = np.argsort(score)[::-1]
    names = ["Bull", "Base", "Bear"] if n_states == 3 else ["Bull", "Bear"]
    return {int(s): names[i] for i, s in enumerate(order)}


@dataclass
class RegimeSummary:
    """Statistics of the most recently fitted model, used by the dashboard."""
    stats: pd.DataFrame          # per regime: annual return, annual vol, expected duration
    transitions: pd.DataFrame    # probability of moving from row regime to column regime


class RegimeDetector:
    def __init__(self, n_states: int = 3, train_window: int = 756, refit_every: int = 63,
                 min_train: int = 504, periods_per_year: int = 252, seed: int = 7,
                 smooth_span: int = 5):
        self.smooth_span = smooth_span
        self.n_states = n_states
        self.train_window = train_window
        self.refit_every = refit_every
        self.min_train = min_train
        self.ppy = periods_per_year
        self.seed = seed
        self.summary: RegimeSummary | None = None

    def _fit(self, X: np.ndarray) -> GaussianHMM:
        best, best_score = None, -np.inf
        for k in range(2):  # a couple of restarts: EM can land in poor local optima
            m = GaussianHMM(n_components=self.n_states, covariance_type="full",
                            n_iter=200, tol=1e-4, random_state=self.seed + k)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    m.fit(X)
                    score = m.score(X)
                except Exception:
                    continue
            if np.isfinite(score) and score > best_score:
                best, best_score = m, score
        if best is None:
            raise RuntimeError("HMM failed to fit")
        return best

    def run(self, close: pd.Series, warm: pd.DataFrame | None = None) -> pd.DataFrame:
        """Walk-forward regime probabilities.

        ``warm`` (optional) holds raw probabilities from an earlier run. Any
        finished block whose dates are all in it is copied instead of refit, so
        a daily refresh only retrains the newest block. Walk-forward blocks never
        change once complete (each model only sees data before its block), so
        this gives the same answer as a cold run, just much faster.

        Returns a DataFrame indexed by date with columns P(Bull), P(Base), P(Bear),
        ``regime`` (most likely label) and ``confidence``. Days before the first
        model is trained are left out.
        """
        feats = make_features(close)
        names = ["Bull", "Base", "Bear"] if self.n_states == 3 else ["Bull", "Bear"]
        n = len(feats)
        if n <= self.min_train + 5:
            raise ValueError(
                f"Need more than {self.min_train} days of history for the regime model; got {n}.")

        values = feats[FEATURES].values
        probs = np.full((n, len(names)), np.nan)
        cols = [f"P({r})" for r in names]
        if warm is not None:
            warm = warm.reindex(columns=cols).dropna()
        model = labels = mu = sd = None

        start = self.min_train
        while start < n:
            end = min(start + self.refit_every, n)
            if warm is not None and end < n:
                block = feats.index[start:end]
                if block.isin(warm.index).all():
                    probs[start:end] = warm.loc[block, cols].values
                    start = end
                    continue
            lo = max(0, start - self.train_window)
            train = values[lo:start]
            mu, sd = train.mean(0), train.std(0) + 1e-12
            model = self._fit((train - mu) / sd)
            labels = _label_states(model, self.n_states)

            # Filter through the training window and the new block in one pass,
            # so the filter is "warmed up" when it reaches the out-of-sample days.
            seq = (values[lo:end] - mu) / sd
            filt = forward_filter(model, seq)[start - lo:]
            for state, name in labels.items():
                probs[start:end, names.index(name)] = filt[:, state]
            start = end

        self.summary = self._summarize(model, labels, mu, sd, names)

        raw = pd.DataFrame(probs, index=feats.index, columns=cols).dropna()
        self.raw = raw  # unsmoothed probabilities, saved for warm starts
        # HMM filtered probabilities are usually near 0 or 1 day to day. A short
        # exponential average (still causal: it only looks backward) turns them
        # into a steadier "how consistently has the model seen this regime" score
        # and cuts down on regime flip-flopping.
        out = raw.ewm(span=self.smooth_span, adjust=False).mean() if self.smooth_span > 1 else raw
        out = out.div(out.sum(axis=1), axis=0)
        out["regime"] = out[cols].idxmax(axis=1).str[2:-1]
        out["confidence"] = out[cols].max(axis=1)
        return out

    def _summarize(self, model, labels, mu, sd, names) -> RegimeSummary:
        rows, order = [], []
        for state, name in sorted(labels.items(), key=lambda kv: names.index(kv[1])):
            mean_ret = model.means_[state, 0] * sd[0] + mu[0]
            var_ret = model.covars_[state][0, 0] * sd[0] ** 2
            stay = model.transmat_[state, state]
            rows.append({
                "Regime": name,
                "Avg annual return": mean_ret * self.ppy,
                "Annual volatility": np.sqrt(var_ret * self.ppy),
                "Typical length (days)": 1.0 / max(1e-9, 1.0 - stay),
            })
            order.append(state)
        stats = pd.DataFrame(rows).set_index("Regime")
        tm = model.transmat_[np.ix_(order, order)]
        transitions = pd.DataFrame(tm, index=stats.index, columns=stats.index)
        return RegimeSummary(stats=stats, transitions=transitions)
