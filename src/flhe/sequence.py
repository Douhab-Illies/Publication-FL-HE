"""Deep temporal baselines (centralized) for the C5 comparison.

These models learn temporal dependencies directly from raw windows of flow features, so they are the fair competitor to
the cheap causal temporal statistics of C2: if a one-layer recurrent or convolutional network over the same temporal
horizon does not beat a linear model fed hand-made rolling statistics, then the statistics already capture the signal, at
a fraction of the parameters and training cost. They are centralized reference baselines, not part of the federated +
encrypted contribution.
"""

from __future__ import annotations

import os

# torch, xgboost and scipy each ship their own OpenMP runtime; loading more than one segfaults on macOS unless this is
# set before torch is imported, and single-threading avoids the matching oversubscription crash. Must precede ``import torch``.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import time

import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)


def make_sequences(features: np.ndarray, window: int) -> np.ndarray:
    """Turn an ordered ``(n, F)`` stream into ``(n, window, F)`` by left-padding the start with zeros.

    ``features`` must already be standardized and hold the rows of a single partition in temporal order, so a window for
    row ``i`` never reaches into another partition (leakage-free given an episode-grouped, order-preserving split).
    """
    n, f = features.shape
    padded = np.vstack([np.zeros((window - 1, f), dtype=np.float32), features.astype(np.float32)])
    return np.stack([padded[i : i + window] for i in range(n)], axis=0)


class _GRU(nn.Module):
    def __init__(self, f: int, hidden: int = 48):
        super().__init__()
        self.rnn = nn.GRU(f, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, T, F]
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


class _LSTM(nn.Module):
    def __init__(self, f: int, hidden: int = 48):
        super().__init__()
        self.rnn = nn.LSTM(f, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


class _CNN1D(nn.Module):
    """A small 1-D CNN over the time axis: two convolutions then global max-pooling."""

    def __init__(self, f: int, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(f, hidden, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, T, F] -> [B, F, T]
        z = self.net(x.transpose(1, 2)).squeeze(-1)
        return self.head(z).squeeze(-1)


class _TCN(nn.Module):
    """A compact temporal convolutional network: two causal, dilated convolutions (dilations 1 and 2)."""

    def __init__(self, f: int, hidden: int = 48):
        super().__init__()
        self.conv1 = nn.Conv1d(f, hidden, kernel_size=2, dilation=1)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=2, dilation=2)
        self.relu = nn.ReLU()
        self.head = nn.Linear(hidden, 1)

    def _causal(self, x: torch.Tensor, conv: nn.Conv1d, dilation: int) -> torch.Tensor:
        pad = (conv.kernel_size[0] - 1) * dilation
        return self.relu(conv(nn.functional.pad(x, (pad, 0))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, T, F]
        z = x.transpose(1, 2)
        z = self._causal(z, self.conv1, 1)
        z = self._causal(z, self.conv2, 2)
        return self.head(z[:, :, -1]).squeeze(-1)


MODELS = {
    "GRU": _GRU,
    "LSTM": _LSTM,
    "1D-CNN": _CNN1D,
    "TCN": _TCN,
}


def train_eval(
    name: str, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, seed: int,
    epochs: int = 20, lr: float = 1e-3, batch: int = 512, hidden: int = 48,
) -> tuple[np.ndarray, int, float]:
    """Train one sequence model and return (test scores, parameter count, train seconds). Class-weighted BCE."""
    torch.manual_seed(seed)
    model = MODELS[name](X_train.shape[2], hidden)
    pos = max(1.0, float((y_train == 1).sum()))
    pos_weight = torch.tensor([float((y_train == 0).sum()) / pos], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    xt = torch.from_numpy(X_train)
    yt = torch.from_numpy(y_train.astype(np.float32))
    start = time.time()
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(xt))
        for i in range(0, len(xt), batch):
            idx = order[i : i + batch]
            optimizer.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            optimizer.step()
    train_seconds = time.time() - start

    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(torch.from_numpy(X_test))).numpy()
    params = sum(p.numel() for p in model.parameters())
    return scores, params, train_seconds
