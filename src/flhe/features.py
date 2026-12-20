"""Causal temporal features (contribution C2).

A single physiological-spoofing flow looks almost normal; what gives it away is how it sits in the recent stream of
flows from the same testbed. For a short window of the most recent flows (the current one included, never a future one,
so the features are causal and computable online), we summarize a few volume and timing columns by their mean, spread,
deviation from the session's long-run median, and range. Appended to the 36 base features, these lift spoofing detection
far above the recall ceiling, and the gain survives a leakage-free split, severe non-IID clients and CKKS (see the
``temporal`` experiment).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Volume and inter-packet-timing columns whose short-term dynamics separate spoofing from normal traffic.
TEMPORAL_COLUMNS = ("SrcLoad", "DstLoad", "SIntPkt", "DIntPkt", "SrcJitter", "DstJitter", "Dur", "Load", "Rate")
STATISTICS = ("mean", "std", "dev_median", "min", "max")


def temporal_features(
    frame: pd.DataFrame, window: int, long: int, columns: tuple[str, ...] = TEMPORAL_COLUMNS
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Rolling summaries over the last ``window`` flows. ``dev_median`` is the window median minus a long-run median.

    Heavy-tailed columns are passed through ``log1p`` first. ``min_periods=1`` lets the features exist from the first
    flow. Because every ``rolling`` here is backward-looking, row i never uses a flow after i.
    """
    base = np.log1p(frame[list(columns)].astype(float).clip(lower=0))
    recent = base.rolling(window, min_periods=1)
    long_median = base.rolling(long, min_periods=1).median()
    blocks = {
        "mean": recent.mean(),
        "std": recent.std().fillna(0.0),
        "dev_median": recent.median() - long_median,
        "min": recent.min(),
        "max": recent.max(),
    }
    features = pd.concat([blocks[name] for name in STATISTICS], axis=1).to_numpy()
    names = tuple(f"{column}_{statistic}_w{window}" for statistic in STATISTICS for column in columns)
    return features, names
