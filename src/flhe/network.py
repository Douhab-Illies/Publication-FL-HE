"""Fully connected network with a sigmoid output, written with NumPy (Section III-D).

``layers = (36, 1)`` is the logistic regression (37 parameters) and ``(36, 64, 32, 1)`` the MLP (4,481 parameters).
The parameters are one flat vector: this is what clients send, what CKKS encrypts and what the server averages.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np


class Network:
    def __init__(self, layers: tuple[int, ...]):
        self.layers = layers
        self.size = sum((inputs + 1) * outputs for inputs, outputs in pairwise(layers))

    def initial_parameters(self, rng: np.random.Generator) -> np.ndarray:
        """Zeros for the (convex) logistic regression, He initialization with null biases for a ReLU network."""
        theta = np.zeros(self.size)
        if len(self.layers) > 2:
            for weights, _ in self._split(theta):
                weights[:] = rng.normal(0.0, np.sqrt(2.0 / weights.shape[0]), weights.shape)
        return theta

    def predict(self, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Probability of the attack class."""
        return self._forward(theta, X)[-1][:, 0]

    def gradient(self, theta: np.ndarray, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> np.ndarray:
        """Gradient of the mean weighted binary cross-entropy."""
        activations = self._forward(theta, X)
        gradient = np.empty(self.size)
        error = ((activations[-1][:, 0] - y) * sample_weight / len(y))[:, None]
        layers = list(zip(self._split(theta), self._split(gradient), activations))
        for (weights, _), (grad_weights, grad_bias), inputs in reversed(layers):
            grad_weights[:] = inputs.T @ error
            grad_bias[:] = error.sum(axis=0)
            error = (error @ weights.T) * (inputs > 0)  # ReLU derivative; unused below the first layer
        return gradient

    def _forward(self, theta: np.ndarray, X: np.ndarray) -> list[np.ndarray]:
        activations = [X]
        *hidden, (weights, bias) = self._split(theta)
        for hidden_weights, hidden_bias in hidden:
            activations.append(np.maximum(activations[-1] @ hidden_weights + hidden_bias, 0.0))
        logits = activations[-1] @ weights + bias
        activations.append(1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500))))
        return activations

    def _split(self, theta: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """Views of the flat vector as (weights, bias) per layer."""
        views, start = [], 0
        for inputs, outputs in pairwise(self.layers):
            middle, end = start + inputs * outputs, start + (inputs + 1) * outputs
            views.append((theta[start:middle].reshape(inputs, outputs), theta[middle:end]))
            start = end
        return views
