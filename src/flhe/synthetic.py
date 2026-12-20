"""Synthetic independent-validation scenario (reviewer objection #1).

No public dataset pairs network flows with patient biometrics under a comparable stealthy man-in-the-middle (MITM)
spoofing attack, so we build a transparent, seeded synthetic scenario to test whether the *mechanism* established in C2
generalizes to a different data-generating process: that MITM-style packet injection is revealed by the temporal dynamics
of the network flows, not by per-flow values.

Design (clearly-labelled synthetic data, never presented as real):
* **Background is real.** The authentic *normal* flows of WUSTL-EHMS-2020 provide the benign stream, in file order.
* **Only the attack is synthetic.** A man-in-the-middle that intercepts and re-injects packets
  *regularises* the inter-packet timing and jitter within an attack burst (machine-paced re-injection), so each flow's
  value stays inside the normal range but the short-window variance collapses; the load is nudged up slightly. The eight
  patient biometrics are left untouched (the MITM relays genuine readings), consistent with the finding that they do not
  betray spoofing.

The attack therefore leaves almost no per-flow fingerprint and a clear temporal one. Whether that is actually detected is
measured, not assumed, by ``contributions.synthetic``; the generator is fixed before any detection is run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data

TIMING_COLUMNS = ("SIntPkt", "DIntPkt", "SrcJitter", "DstJitter")
LOAD_COLUMNS = ("SrcLoad", "DstLoad", "Load", "Rate")


def synthetic_frame(
    frame: pd.DataFrame, seed: int, n_episodes: int = 60, burst: tuple[int, int] = (15, 35),
    regularity: float = 0.10, load_bump: float = 0.03,
) -> pd.DataFrame:
    """Real normal flows with synthetic MITM-spoofing bursts injected into the timing dynamics.

    ``regularity``: residual coefficient of variation of the timing columns inside a burst (lower = more machine-regular).
    ``load_bump``: relative increase of the load columns inside a burst. Both are fixed before detection is measured.
    """
    rng = np.random.default_rng(seed)
    normal = frame[data.categories(frame) == "normal"].reset_index(drop=True).copy()
    n = len(normal)
    category = np.array(["normal"] * n, dtype=object)

    bursts: list[tuple[int, int]] = []
    pos = int(rng.integers(50, 150))
    for _ in range(n_episodes):
        length = int(rng.integers(*burst))
        if pos + length >= n:
            break
        category[pos : pos + length] = "Spoofing"
        bursts.append((pos, pos + length))
        pos += length + int(rng.integers(50, 200))

    for column in TIMING_COLUMNS:
        values = normal[column].to_numpy(dtype=float).copy()
        positive = values[values > 0]
        median = float(np.median(positive)) if positive.size else float(np.median(values))
        for start, end in bursts:  # machine-regular re-injection: tight distribution around the normal median
            values[start:end] = median * (1.0 + regularity * rng.standard_normal(end - start))
        normal[column] = np.clip(values, 0.0, None)

    for column in LOAD_COLUMNS:
        values = normal[column].to_numpy(dtype=float).copy()
        for start, end in bursts:
            values[start:end] = values[start:end] * (1.0 + load_bump)
        normal[column] = values

    normal[data.LABEL] = (category != "normal").astype(float)
    normal[data.CATEGORY] = category
    return normal
