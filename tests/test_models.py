from dataclasses import replace

import numpy as np
import pytest
from sklearn.utils.class_weight import compute_sample_weight

from flhe.crypto import CKKSAggregator, PlainAggregator
from flhe.data import partition_dirichlet, partition_iid
from flhe.fedavg import balanced_weights, train_fedavg
from flhe.forest import _best_split, train_forest
from flhe.network import Network


@pytest.fixture(scope="module")
def toy():
    """Two informative features out of six, and 12% of positives."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1_500, 6))
    y = ((X[:, 0] > 0.8) & (X[:, 1] > -0.3)).astype(float)
    return X, y


class RecordingAggregator(PlainAggregator):
    def __init__(self):
        self.lengths = []

    def sum(self, vectors):
        self.lengths.append(len(vectors[0]))
        return super().sum(vectors)


def test_parameter_counts_match_section_3d():
    assert Network((36, 1)).size == 37
    assert Network((36, 64, 32, 1)).size == 4_481


@pytest.mark.parametrize("layers", [(6, 1), (6, 5, 4, 1)])
def test_gradient_matches_finite_differences(toy, layers):
    X, y = toy[0][:40], toy[1][:40]
    weights = balanced_weights(toy[1])[:40]
    network = Network(layers)
    theta = np.random.default_rng(0).normal(0, 0.5, network.size)

    def loss(parameters):
        p = network.predict(parameters, X)
        return -np.mean(weights * (y * np.log(p) + (1 - y) * np.log(1 - p)))

    steps = 1e-6 * np.eye(network.size)
    numeric = [(loss(theta + step) - loss(theta - step)) / 2e-6 for step in steps]
    np.testing.assert_allclose(network.gradient(theta, X, y, weights), numeric, atol=1e-7)


def test_balanced_weights_match_scikit_learn(toy):
    np.testing.assert_allclose(balanced_weights(toy[1]), compute_sample_weight("balanced", toy[1]))


def test_plaintext_fedavg_is_deterministic_and_encrypted_lr_is_equivalent(toy, config):
    X, y = toy
    parts = partition_iid(y, 3, seed=0)

    def train(aggregator):
        return train_fedavg(Network((6, 1)), X, y, parts, replace(config.fedavg, rounds=5), 0.02, aggregator, seed=0)

    plain = train(PlainAggregator())
    np.testing.assert_array_equal(plain, train(PlainAggregator()))
    np.testing.assert_allclose(train(CKKSAggregator(config.ckks)), plain, atol=1e-6)


def test_forest_sends_74_to_592_values_per_client(data, config):
    aggregator = RecordingAggregator()
    parts = partition_iid(data.y_train, config.clients, config.seed)
    train_forest(data.X_train, data.y_train, parts, replace(config.forest, trees=2), aggregator, config.seed)
    assert aggregator.lengths == [74, 148, 296, 592] * 2  # Table IV


def test_best_split_matches_brute_force():
    rng = np.random.default_rng(3)
    for _ in range(50):
        total = rng.integers(20, 200)
        positives = rng.integers(0, total + 1)
        left = rng.integers(0, total + 1, size=36)
        left_positives = rng.integers(np.maximum(0, left - (total - positives)), np.minimum(left, positives) + 1)

        def impurity(i):
            sides = [(left[i], left_positives[i]), (total - left[i], positives - left_positives[i])]
            return sum(n * (1 - (p / n) ** 2 - (1 - p / n) ** 2) for n, p in sides)

        valid = [i for i in range(36) if 0 < left[i] < total]
        best, *_ = _best_split(np.concatenate([[total, positives], np.column_stack([left, left_positives]).ravel()]))
        assert impurity(best) == pytest.approx(min(map(impurity, valid)))


def test_unsplittable_node_passes_its_samples_to_the_left():
    assert _best_split(np.array([10.0, 4.0, 10.0, 4.0, 0.0, 0.0])) == (None, (10.0, 4.0), (0.0, 0.0))


def test_forest_learns_under_severe_skew(toy, config):
    X, y = toy
    forest = train_forest(X, y, partition_dirichlet(y, 5, 0.5, seed=0), config.forest, PlainAggregator(), seed=0)
    assert np.mean((forest.predict(X) >= 0.5) == y) > 0.93


def test_rounding_the_counts_makes_the_encrypted_forest_exactly_lossless(toy, config):
    X, y = toy
    parts = partition_iid(y, 5, seed=0)
    forest = replace(config.forest, trees=5, round_counts=True)
    plain = train_forest(X, y, parts, forest, PlainAggregator(), seed=0)
    encrypted = train_forest(X, y, parts, forest, CKKSAggregator(config.ckks), seed=0)
    np.testing.assert_array_equal(encrypted.predict(X), plain.predict(X))
