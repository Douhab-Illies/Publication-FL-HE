"""WUSTL-EHMS-2020: download, leakage-free preprocessing, and client partitioning (Sections III-A, III-C-1, IV-H)."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_CSV = Path(__file__).resolve().parents[2] / "data" / "wustl-ehms-2020.csv"
CSV_SHA256 = "8359da96154fa60247df9d75e52d232077acb9886c09c36de2a0aaaee6cf2c25"
_OFFICIAL = "https://www.cse.wustl.edu/~jain/ehms/ftp/wustl-ehms-2020_with_attacks_categories.csv"
# The university server is not reachable from every network; the second URL is the Internet Archive's copy of the first.
CSV_URLS = (_OFFICIAL, f"https://web.archive.org/web/20240813005305id_/{_OFFICIAL}")

LABEL = "Label"
FLAGS = "Flgs"
CATEGORY = "Attack Category"
FLAG_VALUES = ("e", "M", "eR", "e s", "M *", "M d", "MR")

# Columns that give the class away or identify a device. The label was derived from SrcMac by the dataset's authors.
LEAKING_COLUMNS = ("Attack Category", "SrcMac", "DstMac", "SrcAddr", "DstAddr", "Sport", "Dport", "Packet_num")
# Columns holding a single value over the whole dataset.
CONSTANT_COLUMNS = ("Dir", "SrcGap", "DstGap", "DIntPktAct", "dMinPktSz", "Trans")
FLOW_FEATURES = (
    "SrcBytes", "DstBytes", "SrcLoad", "DstLoad", "SIntPkt", "DIntPkt", "SIntPktAct", "SrcJitter", "DstJitter",
    "sMaxPktSz", "dMaxPktSz", "sMinPktSz", "Dur", "TotPkts", "TotBytes", "Load", "Loss", "pLoss", "pSrcLoss",
    "pDstLoss", "Rate",
)  # fmt: skip
BIOMETRIC_FEATURES = ("Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST")
NUMERIC_FEATURES = FLOW_FEATURES + BIOMETRIC_FEATURES


@dataclass(frozen=True)
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: tuple[str, ...]


def download(dest: Path = DEFAULT_CSV) -> Path:
    """Fetch the official CSV, falling back on the Internet Archive, and check its SHA-256."""
    if dest.exists() and _sha256(dest.read_bytes()) == CSV_SHA256:
        return dest
    errors = []
    for url in CSV_URLS:
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                content = response.read()
        except OSError as error:
            errors.append(f"{url}: {error}")
            continue
        if _sha256(content) == CSV_SHA256:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content)
            return dest
        errors.append(f"{url}: checksum mismatch")
    raise RuntimeError("could not download WUSTL-EHMS-2020:\n  " + "\n  ".join(errors))


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_frame(path: Path = DEFAULT_CSV) -> pd.DataFrame:
    """The raw CSV, kept in file order, which for this single-session testbed is time order (see splits.py)."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `flhe download` first")
    return pd.read_csv(path, low_memory=False)


def labels(frame: pd.DataFrame) -> np.ndarray:
    return frame[LABEL].to_numpy(dtype=float)


def categories(frame: pd.DataFrame) -> np.ndarray:
    """'normal', 'Spoofing' or 'Data Alteration' per flow. The label alone cannot tell the two attacks apart."""
    return frame[CATEGORY].to_numpy()


def base_features(frame: pd.DataFrame) -> tuple[np.ndarray, tuple[str, ...]]:
    """The 36 unscaled features of Section III-A: 29 numerical ones then 7 one-hot TCP flags."""
    flags = pd.Categorical(frame[FLAGS].str.strip(), categories=FLAG_VALUES)  # ARGUS pads this field with spaces
    if flags.isna().any():
        raise ValueError(f"unknown values in column {FLAGS}: {set(frame[FLAGS][flags.isna()])}")
    numeric = frame[list(NUMERIC_FEATURES)].to_numpy(dtype=float)
    one_hot = np.eye(len(FLAG_VALUES))[flags.codes]
    names = NUMERIC_FEATURES + tuple(f"{FLAGS}={value}" for value in FLAG_VALUES)
    return np.hstack([numeric, one_hot]), names


def make_dataset(
    features: np.ndarray, y: np.ndarray, names: tuple[str, ...], train: np.ndarray, test: np.ndarray, scale: int
) -> Dataset:
    """Standardize the first ``scale`` columns on the training part only; the rest (one-hot indicators) pass through."""
    block = features[:, :scale]
    mean, std = block[train].mean(axis=0), block[train].std(axis=0)
    standardized = (block - mean) / np.where(std == 0, 1.0, std)
    X = np.hstack([standardized, features[:, scale:]])
    return Dataset(X[train], y[train], X[test], y[test], names)


def load(seed: int, test_size: float, path: Path = DEFAULT_CSV) -> Dataset:
    """36 features per flow: 29 z-scored numerical ones (scaler fitted on the training part) and 7 one-hot TCP flags."""
    frame = load_frame(path)
    features, names = base_features(frame)
    y = labels(frame)
    train, test = train_test_split(np.arange(len(y)), test_size=test_size, stratify=y, random_state=seed)
    return make_dataset(features, y, names, train, test, scale=len(NUMERIC_FEATURES))


def partition_iid(y: np.ndarray, clients: int, seed: int) -> list[np.ndarray]:
    """Random shuffle, then equal shares (about 2,448 flows per client)."""
    return np.array_split(np.random.default_rng(seed).permutation(len(y)), clients)


def partition_dirichlet(y: np.ndarray, clients: int, alpha: float, seed: int) -> list[np.ndarray]:
    """Label skew: each class is spread over the clients with proportions drawn from Dirichlet(alpha).

    With seed 42 this gives exactly the per-client attack prevalences quoted in Section IV-H:
    4.9%-35.7% for alpha = 5 and 0.2%-45.0% for alpha = 0.5.
    """
    rng = np.random.default_rng(seed)
    shares: list[list[np.ndarray]] = [[] for _ in range(clients)]
    for label in (0, 1):
        members = np.flatnonzero(y == label)
        rng.shuffle(members)
        cuts = (np.cumsum(rng.dirichlet([alpha] * clients)) * len(members)).astype(int)[:-1]
        for share, chunk in zip(shares, np.split(members, cuts)):
            share.append(chunk)
    return [np.concatenate(share) for share in shares]
