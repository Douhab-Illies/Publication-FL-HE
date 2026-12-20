"""Tests for the follow-up contributions C1-C4."""

import numpy as np
import pandas as pd
import pytest

from flhe import data, features, splits
from flhe.contributions import GridAggregator, _ciciomt_family, _temporal, base_dataset, enriched_dataset, per_attack
from flhe.crypto import CKKSAggregator, PlainAggregator
from flhe.fedavg import train_fedavg
from flhe.network import Network


@pytest.fixture(scope="module")
def frame():
    if not data.DEFAULT_CSV.exists():
        pytest.skip("dataset missing: run `flhe download`")
    return data.load_frame()


def test_temporal_features_are_causal():
    """Changing a flow must not move any temporal feature of an earlier flow (no look-ahead)."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({column: rng.random(200) for column in features.TEMPORAL_COLUMNS})
    before, _ = features.temporal_features(frame, window=10, long=50)
    frame.iloc[150] += 5.0
    after, _ = features.temporal_features(frame, window=10, long=50)
    np.testing.assert_array_equal(before[:150], after[:150])
    assert not np.array_equal(before[150], after[150])


def test_temporal_no_cross_partition_leak():
    """C3 leakage fix: perturbing a TEST flow must never move any TRAIN flow's temporal features."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({column: rng.random(200) for column in features.TEMPORAL_COLUMNS})
    train = np.arange(0, 200, 2)  # even rows
    test = np.arange(1, 200, 2)  # odd rows
    before, _ = _temporal(frame, train, test, window=10, long=50)
    perturbed = frame.copy()
    perturbed.iloc[101] += 10.0  # a test row
    after, _ = _temporal(perturbed, train, test, window=10, long=50)
    np.testing.assert_array_equal(before[train], after[train])  # train side untouched
    assert not np.array_equal(before[101], after[101])  # the perturbed test row does change


def test_temporal_partition_alignment():
    """Per-partition features land on the right rows: the train block equals a standalone roll over the train rows."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({column: rng.random(60) for column in features.TEMPORAL_COLUMNS})
    train = np.array([0, 1, 2, 5, 6, 9, 10, 20, 21, 40, 41, 59])
    test = np.setdiff1d(np.arange(60), train)
    out, _ = _temporal(frame, train, test, window=4, long=10)
    standalone, _ = features.temporal_features(frame.iloc[np.sort(train)].reset_index(drop=True), window=4, long=10)
    np.testing.assert_array_equal(out[np.sort(train)], standalone)


def test_ciciomt_family_mapping():
    """CICIoMT2024 capture filenames map to the dataset's coarse attack families; Benign is the normal class."""
    cases = {
        "Benign_test.pcap.csv": "Normal",
        "ARP_Spoofing_test.pcap.csv": "ARP spoofing",
        "MQTT-DDoS-Connect_Flood_train.pcap.csv": "MQTT",
        "MQTT-Malformed_Data_test.pcap.csv": "MQTT",
        "Recon-Port_Scan_test.pcap.csv": "Recon",
        "TCP_IP-DDoS-ICMP1_train.pcap.csv": "DDoS",
        "TCP_IP-DoS-SYN_test.pcap.csv": "DoS",
    }
    for filename, family in cases.items():
        assert _ciciomt_family(filename) == family


def test_temporal_features_shape_and_names():
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({column: rng.random(50) for column in features.TEMPORAL_COLUMNS})
    values, names = features.temporal_features(frame, window=5, long=20)
    assert values.shape == (50, len(features.TEMPORAL_COLUMNS) * len(features.STATISTICS))
    assert len(names) == values.shape[1] and len(set(names)) == len(names)
    assert not np.isnan(values).any()


def test_episode_split_keeps_each_burst_whole(frame):
    y, category = data.labels(frame), data.categories(frame)
    episode = splits.episode_ids(category)
    train, test = splits.split("episode", y, category, test_size=0.25, seed=42)
    assert not set(episode[train]) & set(episode[test])  # no episode is split across the boundary
    np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), np.arange(len(y)))


def test_chronological_split_is_a_suffix(frame):
    y, category = data.labels(frame), data.categories(frame)
    train, test = splits.split("chronological", y, category, test_size=0.25, seed=42)
    assert train.max() < test.min()


@pytest.mark.parametrize("kind", ["random", "chronological", "episode"])
def test_folds_partition_the_data(frame, kind):
    y, category = data.labels(frame), data.categories(frame)
    folds = splits.folds(kind, y, category, n_folds=5, seed=0)
    assert len(folds) == 5
    test_union = np.concatenate([test for _, test in folds])
    np.testing.assert_array_equal(np.sort(test_union), np.arange(len(y)))
    for train, test in folds:
        assert not set(train) & set(test)


def test_enriched_dataset_extends_the_base_one(frame, config):
    y, category = data.labels(frame), data.categories(frame)
    train, test = splits.split("episode", y, category, config.test_size, config.seed)
    base = base_dataset(frame, train, test)
    enriched = enriched_dataset(frame, config, train, test)
    added = len(features.TEMPORAL_COLUMNS) * len(features.STATISTICS)
    assert enriched.X_train.shape[1] == base.X_train.shape[1] + added
    assert enriched.feature_names[: len(data.NUMERIC_FEATURES)] == base.feature_names[: len(data.NUMERIC_FEATURES)]


def test_per_attack_recall_matches_a_hand_count():
    category = np.array(["normal", "normal", "Spoofing", "Spoofing", "Data Alteration"])
    scores = np.array([0.1, 0.9, 0.9, 0.2, 0.8])
    result = per_attack(category, scores, threshold=0.5)
    assert result["recall Spoofing"] == 0.5
    assert result["recall Data Alteration"] == 1.0
    assert result["FPR"] == 0.5


def test_grid_aggregator_makes_encrypted_training_bit_identical(frame, config):
    """C4: with grid rounding, a plaintext and a CKKS run from the same seed give the exact same MLP."""
    y, category = data.labels(frame), data.categories(frame)
    train, test = splits.split("episode", y, category, config.test_size, config.seed)
    dataset = base_dataset(frame, train, test)
    parts = data.partition_iid(dataset.y_train, config.clients, config.seed)
    network = Network((dataset.X_train.shape[1], *config.fedavg.mlp_hidden, 1))

    def run(inner):
        grid = GridAggregator(inner, config.contributions.grid_bits)
        return train_fedavg(network, dataset.X_train, dataset.y_train, parts, config.fedavg,
                            config.fedavg.mlp_learning_rate, grid, config.seed)

    np.testing.assert_array_equal(run(CKKSAggregator(config.ckks)), run(PlainAggregator()))


def test_grid_aggregator_sum_is_a_grid_multiple(config):
    grid = GridAggregator(PlainAggregator(), bits=20)
    vectors = list(np.random.default_rng(0).normal(0, 0.01, (5, 40)))
    result = grid.sum(vectors)
    np.testing.assert_allclose(result / 2.0**-20, np.rint(result / 2.0**-20))
