"""FedAvg over encrypted or plaintext updates (Section III-C, Eq. 1). Used by the federated LR and MLP."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .config import FedAvgConfig
from .crypto import Aggregator
from .network import Network

BETA1, BETA2, EPSILON = 0.9, 0.999, 1e-8


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """scikit-learn's ``class_weight="balanced"``, from the class counts of the whole federation.

    The counts are global on purpose. With per-client counts, a client that has almost no attack gives each one a huge
    weight, and the results under severe skew no longer look like Table VI.
    """
    counts = np.bincount(y.astype(int), minlength=2)
    return (len(y) / (2.0 * counts))[y.astype(int)]


def train_fedavg(
    network: Network,
    X: np.ndarray,
    y: np.ndarray,
    parts: list[np.ndarray],
    config: FedAvgConfig,
    learning_rate: float,
    aggregator: Aggregator,
    seed: int,
    on_round: Callable[[np.ndarray], None] | None = None,
) -> np.ndarray:
    """Train on the clients' index sets ``parts`` and return the global parameters.

    ``on_round`` receives the global parameters after each round. All the randomness comes from ``seed`` except the
    encryption noise, which CKKS draws itself and which cannot be seeded.
    """
    weights = balanced_weights(y)
    theta = network.initial_parameters(np.random.default_rng(seed))
    for round_ in range(config.rounds):
        deltas = []
        for client, part in enumerate(parts):
            rng = np.random.default_rng((seed, round_, client))
            local = _local_training(network, theta, X[part], y[part], weights[part], config, learning_rate, rng)
            deltas.append(local - theta)
        theta = theta + aggregator.sum(deltas) / len(parts)
        if on_round:
            on_round(theta)
    return theta


def _local_training(
    network: Network,
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    config: FedAvgConfig,
    learning_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """E epochs of mini-batch Adam from the global parameters. The moments start from zero at every round."""
    theta = theta.copy()
    first, second, step = np.zeros_like(theta), np.zeros_like(theta), 0
    for _ in range(config.local_epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), config.batch_size):
            batch = order[start : start + config.batch_size]
            gradient = network.gradient(theta, X[batch], y[batch], weights[batch])
            step += 1
            first = BETA1 * first + (1 - BETA1) * gradient
            second = BETA2 * second + (1 - BETA2) * gradient**2
            corrected = np.sqrt(second / (1 - BETA2**step)) + EPSILON
            theta -= learning_rate * first / (1 - BETA1**step) / corrected
    return theta
