"""Centralized, non-federated references (Section III-D)."""

from __future__ import annotations

import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import LinearSVC


def linear_svm_scores(X: np.ndarray, y: np.ndarray, X_test: np.ndarray, seed: int) -> np.ndarray:
    """Signed distance to the hyperplane: the decision threshold is 0, not 0.5."""
    model = LinearSVC(class_weight="balanced", random_state=seed, max_iter=20_000)
    return model.fit(X, y).decision_function(X_test)


def naive_bayes_scores(X: np.ndarray, y: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    return GaussianNB().fit(X, y).predict_proba(X_test)[:, 1]
