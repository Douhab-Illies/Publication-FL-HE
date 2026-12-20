"""Leakage-free train/test splits and the leakage audit (contribution C3).

WUSTL-EHMS-2020 is a single recording session, so a flow and its neighbours in file order are seconds apart and almost
identical. A plain stratified random split then puts near-duplicates of the same burst on both sides, which flatters any
model. Two columns make this worse: ``Packet_num`` is a running counter that encodes time directly, and the flow flag
``Flgs=M`` marks almost every Data Alteration flow. We therefore drop those columns (see ``data.LEAKING_COLUMNS``) and
compare three ways of splitting:

* ``random``        - stratified, as in the paper; the optimistic bound.
* ``chronological`` - the last fraction of the session is the test set; the pessimistic, deployment-like bound.
* ``episode``       - whole attack bursts (with the quiet traffic around them) are kept together; the honest estimate.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

Fold = tuple[np.ndarray, np.ndarray]


def episode_ids(category: np.ndarray) -> np.ndarray:
    """Group the stream into episodes, cutting in the middle of each stretch of normal traffic.

    An episode is one attack burst together with the normal flows that surround it, so no burst is split across the
    train/test boundary. Consecutive runs of identical labels are found first, then every normal run is halved.
    """
    label = pd.Series(category)
    run = (label != label.shift()).cumsum().to_numpy()
    cuts = [rows[len(rows) // 2] for run_id in np.unique(run) if category[(rows := np.flatnonzero(run == run_id))[0]] == "normal"]
    return np.searchsorted(cuts, np.arange(len(category)), side="right")


def _episode_kind(category: np.ndarray, episode: np.ndarray) -> np.ndarray:
    """The attack type that names each episode ('normal' if it holds none), used only to stratify the split."""
    return np.array([next((k for k in category[episode == e] if k != "normal"), "normal") for e in np.unique(episode)])


def split(kind: str, y: np.ndarray, category: np.ndarray, test_size: float, seed: int) -> Fold:
    """One train/test split of the requested kind."""
    index = np.arange(len(y))
    if kind == "random":
        return train_test_split(index, test_size=test_size, stratify=y, random_state=seed)
    if kind == "chronological":
        cut = int(round(len(y) * (1 - test_size)))
        return index[:cut], index[cut:]
    if kind == "episode":
        episode = episode_ids(category)
        groups = np.unique(episode)
        train_groups, test_groups = train_test_split(
            groups, test_size=test_size, stratify=_episode_kind(category, episode), random_state=seed
        )
        return index[np.isin(episode, train_groups)], index[np.isin(episode, test_groups)]
    raise ValueError(f"unknown split: {kind}")


def inner_folds(train: np.ndarray, category: np.ndarray, n_folds: int, seed: int) -> list[Fold]:
    """Episode-grouped CV folds WITHIN a given outer-train set, returned as indices into the original frame.

    Used by the nested cross-validation (contribution C3): hyper-parameters are chosen on these inner folds, so the
    outer test set is never seen during model or window selection.
    """
    episode = episode_ids(category)
    sub = episode[train]
    groups = np.unique(sub)
    kinds = np.array([next((k for k in category[train][sub == g] if k != "normal"), "normal") for g in groups])
    splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    with warnings.catch_warnings():  # pure-normal groups may be fewer than the folds; harmless
        warnings.simplefilter("ignore")
        return [
            (train[np.isin(sub, groups[tr])], train[np.isin(sub, groups[te])])
            for tr, te in splitter.split(groups, kinds)
        ]


def folds(kind: str, y: np.ndarray, category: np.ndarray, n_folds: int, seed: int) -> list[Fold]:
    """``n_folds`` cross-validation folds, grouped by episode when ``kind == 'episode'``."""
    index = np.arange(len(y))
    if kind == "episode":
        episode = episode_ids(category)
        groups = np.unique(episode)
        splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
        kinds = _episode_kind(category, episode)
        with warnings.catch_warnings():  # the two pure-normal episodes are fewer than the folds; harmless
            warnings.simplefilter("ignore")
            return [
                (index[np.isin(episode, groups[tr])], index[np.isin(episode, groups[te])])
                for tr, te in splitter.split(groups, kinds)
            ]
    if kind == "chronological":
        blocks = np.array_split(index, n_folds)
        return [(np.setdiff1d(index, block), block) for block in blocks]
    return [(tr, te) for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(index, y)]
