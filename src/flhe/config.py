"""Typed view of ``configs/paper.yaml``. Unknown or missing keys are errors, not silent defaults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PAPER_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "paper.yaml"


@dataclass(frozen=True)
class FedAvgConfig:
    rounds: int
    local_epochs: int
    batch_size: int
    lr_learning_rate: float
    mlp_learning_rate: float
    mlp_hidden: list[int]


@dataclass(frozen=True)
class ForestConfig:
    trees: int
    depth: int
    features_per_node: int
    thresholds_per_feature: int
    round_counts: bool


@dataclass(frozen=True)
class CKKSConfig:
    poly_modulus_degree: int
    coeff_mod_bit_sizes: list[int]
    scale_bits: int

    @property
    def slots(self) -> int:
        return self.poly_modulus_degree // 2


@dataclass(frozen=True)
class ExperimentsConfig:
    thresholds: list[float]
    stability_runs: int
    dirichlet_alphas: list[float]


@dataclass(frozen=True)
class ContributionsConfig:
    """Settings of the new experiments (contributions C1-C4), kept apart from the paper's own hyper-parameters."""

    temporal_window: int
    temporal_long: int
    folds: int
    non_iid_alpha: float
    grid_bits: int
    generalize_flows: str | None


@dataclass(frozen=True)
class Config:
    seed: int
    test_size: float
    clients: int
    fedavg: FedAvgConfig
    forest: ForestConfig
    ckks: CKKSConfig
    experiments: ExperimentsConfig
    contributions: ContributionsConfig


def load_config(path: str | Path = PAPER_CONFIG) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    sections = {
        "fedavg": FedAvgConfig,
        "forest": ForestConfig,
        "ckks": CKKSConfig,
        "experiments": ExperimentsConfig,
        "contributions": ContributionsConfig,
    }
    return Config(**{key: sections[key](**value) if key in sections else value for key, value in raw.items()})
