import numpy as np
import pytest

from flhe.baselines import linear_svm_scores, naive_bayes_scores
from flhe.data import LABEL, LEAKING_COLUMNS, partition_dirichlet, partition_iid
from flhe.metrics import evaluate


def test_split_and_features_match_section_3a(data):
    assert data.X_train.shape == (12_238, 36)
    assert data.X_test.shape == (4_080, 36)
    for y in (data.y_train, data.y_test):
        assert y.mean() == pytest.approx(0.125, abs=1e-3)
    assert not set(data.feature_names) & {*LEAKING_COLUMNS, LABEL}


def test_scaler_is_fitted_on_the_training_part_only(data):
    np.testing.assert_allclose(data.X_train[:, :29].mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(data.X_train[:, :29].std(axis=0), 1, atol=1e-9)
    assert np.abs(data.X_test[:, :29].mean(axis=0)).max() > 1e-4
    np.testing.assert_array_equal(data.X_train[:, 29:].sum(axis=1), 1)


@pytest.mark.parametrize(("alpha", "low", "high"), [(5.0, 4.9, 35.7), (0.5, 0.2, 45.0)])
def test_dirichlet_prevalences_match_section_4h(data, config, alpha, low, high):
    parts = partition_dirichlet(data.y_train, config.clients, alpha, config.seed)
    prevalences = [100 * data.y_train[part].mean() for part in parts]
    assert (round(min(prevalences), 1), round(max(prevalences), 1)) == (low, high)


def test_partitions_give_each_sample_to_exactly_one_client(data, config):
    for parts in (
        partition_iid(data.y_train, config.clients, config.seed),
        partition_dirichlet(data.y_train, config.clients, 0.5, config.seed),
    ):
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(data.y_train)))


def test_centralized_baselines_match_table_2(data, config):
    svm = evaluate(data.y_test, linear_svm_scores(data.X_train, data.y_train, data.X_test, config.seed), 0.0)
    gnb = evaluate(data.y_test, naive_bayes_scores(data.X_train, data.y_train, data.X_test))
    assert list(svm.values()) == pytest.approx([0.920, 0.719, 0.600, 0.654, 0.864, 0.722], abs=6e-4)
    assert list(gnb.values()) == pytest.approx([0.939, 0.917, 0.563, 0.697, 0.788, 0.642], abs=6e-4)
