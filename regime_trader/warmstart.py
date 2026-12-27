"""Warm-start files for the regime model.

Retraining the walk-forward HMM from scratch means ~40 model fits, which is slow
on a small cloud server. Finished blocks never change, so we save their raw
probabilities and reuse them; a refresh then only retrains the newest block.

Two places are checked: ``snapshot/`` (committed to the repo, so a freshly
started cloud app is fast on its first visit) and ``data_cache/`` (written
locally after every run, not committed).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_DIR = ROOT / "snapshot"
CACHE_DIR = ROOT / "data_cache"


def key(s) -> str:
    parts = [s.ticker, s.start, s.n_states, s.train_window, s.refit_every, s.min_train, s.periods_per_year]
    return "regimes_" + "_".join(str(p) for p in parts).replace("/", "-")


def load(s) -> pd.DataFrame | None:
    best = None
    for folder in (CACHE_DIR, SNAPSHOT_DIR):
        p = folder / f"{key(s)}.csv"
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p, index_col=0, parse_dates=True)
        except Exception:
            continue
        if best is None or df.index.max() > best.index.max():
            best = df
    return best


def save(s, raw: pd.DataFrame, folder: Path = CACHE_DIR) -> None:
    if raw is None or raw.empty:
        return
    try:
        folder.mkdir(exist_ok=True)
        raw.to_csv(folder / f"{key(s)}.csv", float_format="%.6g")
    except OSError:
        pass  # read-only filesystem: warm start is only an optimization
