"""Federated Random Forest by encrypted histogram aggregation (Section III-C-3, Eq. 2).

Trees grow one level at a time, one communication round per level. For each node of the level, a client sends

    [n, n_pos, (n_left, n_left_pos) for each of the 6 features x 6 thresholds]        (74 values)

so a round carries 74, 148, 296 then 592 values. The aggregator returns the sum over the clients, and the server picks
the split with the lowest weighted Gini impurity. Leaf values come from the counts of the last level.

The trees are complete: a node that cannot be split sends all its samples to the left. The size of a message therefore
says nothing about the data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ForestConfig
from .crypto import Aggregator


@dataclass(frozen=True)
class Tree:
    """Complete binary tree in heap order: the children of node i are 2i + 1 (left) and 2i + 2 (right)."""

    feature: np.ndarray
    threshold: np.ndarray
    leaf_value: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        node = np.zeros(len(X), dtype=int)
        while node[0] < len(self.feature):  # every sample is at the same depth
            node = _descend(X, node, self.feature, self.threshold)
        return self.leaf_value[node - len(self.feature)]


@dataclass(frozen=True)
class Forest:
    trees: list[Tree]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Probability of the attack class: mean of the trees' leaf values."""
        return np.mean([tree.predict(X) for tree in self.trees], axis=0)


def _quantile_levels(config: ForestConfig) -> np.ndarray:
    return np.arange(1, config.thresholds_per_feature + 1) / (config.thresholds_per_feature + 1)


def federated_thresholds(X: np.ndarray, parts: list[np.ndarray], config: ForestConfig) -> np.ndarray:
    """Candidate split thresholds without pooling raw data: each client quantiles its own rows and the server averages
    the quantile values across clients (contribution C4/#4). Only ``thresholds_per_feature * n_features`` scalars leave
    each client, never raw samples."""
    levels = _quantile_levels(config)
    per_client = [np.quantile(X[part], levels, axis=0).T for part in parts]
    return np.mean(per_client, axis=0)


def train_forest(
    X: np.ndarray,
    y: np.ndarray,
    parts: list[np.ndarray],
    config: ForestConfig,
    aggregator: Aggregator,
    seed: int,
    thresholds: np.ndarray | None = None,
) -> Forest:
    # Candidate thresholds are quantiles of the pooled training set by default, fixed before training like the feature
    # scaler; pass ``thresholds`` (e.g. from ``federated_thresholds``) to avoid pooling raw client data.
    if thresholds is None:
        thresholds = np.quantile(X, _quantile_levels(config), axis=0).T
    clients = [(X[part], y[part]) for part in parts]
    return Forest([_grow_tree(clients, thresholds, config, aggregator, (seed, tree)) for tree in range(config.trees)])


def _grow_tree(
    clients: list[tuple[np.ndarray, np.ndarray]],
    thresholds: np.ndarray,
    config: ForestConfig,
    aggregator: Aggregator,
    seed: tuple[int, int],
) -> Tree:
    n_features = len(thresholds)
    feature = np.zeros(2**config.depth - 1, dtype=int)
    threshold = np.full(2**config.depth - 1, np.inf)
    server_rng = np.random.default_rng(seed)
    # Each client bootstraps its own samples: weight = number of times the sample was drawn.
    bootstraps = []
    for client, (_, y) in enumerate(clients):
        draws = np.random.default_rng((*seed, client)).integers(len(y), size=len(y))
        bootstraps.append(np.bincount(draws, minlength=len(y)).astype(float))
    positions = [np.zeros(len(y), dtype=int) for _, y in clients]

    for depth in range(config.depth):
        nodes = range(2**depth - 1, 2 ** (depth + 1) - 1)
        candidates = [server_rng.choice(n_features, config.features_per_node, replace=False) for _ in nodes]
        counts = aggregator.sum(
            [
                _client_counts(X, y, weight, position, nodes, candidates, thresholds)
                for (X, y), weight, position in zip(clients, bootstraps, positions)
            ]
        )
        if config.round_counts:
            counts = np.rint(counts)

        children = []
        for node, features, node_counts in zip(nodes, candidates, counts.reshape(len(candidates), -1)):
            best, left, right = _best_split(node_counts)
            if best is not None:
                feature[node] = features[best // config.thresholds_per_feature]
                threshold[node] = thresholds[feature[node], best % config.thresholds_per_feature]
            children += [left, right]
        positions = [_descend(X, position, feature, threshold) for (X, _), position in zip(clients, positions)]

    leaf_value = np.array([np.clip(positives / total, 0.0, 1.0) if total > 0.5 else 0.0 for total, positives in children])
    return Tree(feature, threshold, leaf_value)


def _client_counts(
    X: np.ndarray,
    y: np.ndarray,
    weight: np.ndarray,
    position: np.ndarray,
    nodes: range,
    candidates: list[np.ndarray],
    thresholds: np.ndarray,
) -> np.ndarray:
    """What one client reports for one level: its weighted sample counts, node after node."""
    reports = []
    for node, features in zip(nodes, candidates):
        here = position == node
        goes_left = X[here][:, features, None] <= thresholds[features]  # (samples, features, thresholds)
        samples, attacks = weight[here], weight[here] * y[here]
        left = np.tensordot(samples, goes_left, axes=1).ravel()
        left_attacks = np.tensordot(attacks, goes_left, axes=1).ravel()
        reports += [[samples.sum(), attacks.sum()], np.column_stack([left, left_attacks]).ravel()]
    return np.concatenate(reports)


def _best_split(counts: np.ndarray) -> tuple[int | None, tuple[float, float], tuple[float, float]]:
    """Candidate with the lowest weighted Gini impurity, and the (total, positives) counts of both children.

    Counts decrypted from CKKS are not exactly integers, so "empty" means less than half a sample.
    """
    total, positives = counts[:2]
    left, left_positive = counts[2::2], counts[3::2]
    right, right_positive = total - left, positives - left_positive
    valid = np.flatnonzero((left > 0.5) & (right > 0.5))
    if len(valid) == 0:
        return None, (total, positives), (0.0, 0.0)
    impurity = _gini_mass(left[valid], left_positive[valid]) + _gini_mass(right[valid], right_positive[valid])
    best = valid[np.argmin(impurity)]
    return int(best), (left[best], left_positive[best]), (right[best], right_positive[best])


def _gini_mass(total: np.ndarray, positives: np.ndarray) -> np.ndarray:
    """Number of samples times their Gini impurity, 2p(1 - p)."""
    return 2.0 * positives * (total - positives) / total


def _descend(X: np.ndarray, node: np.ndarray, feature: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    goes_right = X[np.arange(len(X)), feature[node]] > threshold[node]
    return 2 * node + 1 + goes_right
