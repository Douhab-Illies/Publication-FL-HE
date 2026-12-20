"""The experiments of Section IV. Each one writes its raw numbers as CSV and returns a Markdown section.

In the Markdown tables a cell reads ``reproduced (published)``.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from . import paper, plots
from .baselines import linear_svm_scores, naive_bayes_scores
from .config import Config
from .crypto import Aggregator, CKKSAggregator, KeyHolder, PlainAggregator
from .data import Dataset, load, partition_dirichlet, partition_iid
from .fedavg import train_fedavg
from .forest import train_forest
from .metrics import METRICS, evaluate
from .network import Network

FEDERATED = ("Fed. LR", "Fed. RF", "Fed. MLP")


def federated_scores(
    model: str,
    data: Dataset,
    parts: list[np.ndarray],
    config: Config,
    aggregator: Aggregator,
    on_round: Callable[[Network, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Train one federated model and return its attack probabilities on the test set."""
    if model == "Fed. RF":
        forest = train_forest(data.X_train, data.y_train, parts, config.forest, aggregator, config.seed)
        return forest.predict(data.X_test)
    hidden, learning_rate = {
        "Fed. LR": ((), config.fedavg.lr_learning_rate),
        "Fed. MLP": (config.fedavg.mlp_hidden, config.fedavg.mlp_learning_rate),
    }[model]
    network = Network((data.X_train.shape[1], *hidden, 1))
    theta = train_fedavg(
        network,
        data.X_train,
        data.y_train,
        parts,
        config.fedavg,
        learning_rate,
        aggregator,
        config.seed,
        on_round=on_round and (lambda parameters: on_round(network, parameters)),
    )
    return network.predict(theta, data.X_test)


def compare(config: Config, data: Dataset, out: Path) -> str:
    """Table II and Figures 2-4: the five classifiers, the federated ones under CKKS."""
    parts = partition_iid(data.y_train, config.clients, config.seed)
    scores = {model: federated_scores(model, data, parts, config, CKKSAggregator(config.ckks)) for model in FEDERATED}
    scores["Lin. SVM"] = linear_svm_scores(data.X_train, data.y_train, data.X_test, config.seed)
    scores["GNB"] = naive_bayes_scores(data.X_train, data.y_train, data.X_test)
    scores = {model: scores[model] for model in paper.TABLE_2}  # column order of the paper

    results = pd.DataFrame(
        {model: evaluate(data.y_test, s, 0.0 if model == "Lin. SVM" else 0.5) for model, s in scores.items()}
    )
    results.to_csv(out / "table2_comparison.csv", index_label="metric")
    pd.DataFrame(scores).assign(label=data.y_test.astype(int)).to_csv(out / "test_scores.csv", index=False)
    plots.roc_curves(data.y_test, scores, out / "fig2_roc")
    plots.precision_recall_curves(data.y_test, scores, out / "fig3_precision_recall")
    plots.metric_bars(results, out / "fig4_metrics")

    table = _versus(results, pd.DataFrame(paper.TABLE_2, index=METRICS))
    return f"## Table II: five classifiers, IID clients, CKKS on\n\n{_markdown(table, 'Metric')}\n"


def threshold(config: Config, data: Dataset, out: Path) -> str:
    """Table III: decision threshold of the federated LR, and the same sweep for GNB."""
    parts = partition_iid(data.y_train, config.clients, config.seed)
    scores = {
        "Fed. LR": federated_scores("Fed. LR", data, parts, config, CKKSAggregator(config.ckks)),
        "GNB": naive_bayes_scores(data.X_train, data.y_train, data.X_test),
    }
    sweep = {
        model: pd.DataFrame({tau: evaluate(data.y_test, s, tau) for tau in config.experiments.thresholds}).T
        for model, s in scores.items()
    }
    pd.concat(sweep, names=["model", "tau"]).to_csv(out / "table3_threshold.csv")

    published = pd.DataFrame(paper.TABLE_3, index=paper.TABLE_3_COLUMNS).T
    table = _versus(sweep["Fed. LR"][list(paper.TABLE_3_COLUMNS)], published)
    recall = sweep["GNB"]["Recall"]
    return (
        f"## Table III: decision threshold of the federated LR\n\n{_markdown(table, 'tau')}\n\n"
        f"GNB over the same range: recall {recall.iloc[0]:.4f} to {recall.iloc[-1]:.4f} (0.563 to 0.564).\n"
    )


def overhead(config: Config, data: Dataset, out: Path) -> str:
    """Table IV, and the numerical effect of CKKS noise on the three federated models."""
    costs = {model: _in_fresh_process(_measure_costs, config, model) for model in FEDERATED}
    pd.concat(costs, names=["model", "round"]).to_csv(out / "table4_costs_per_round.csv")
    table = {}
    for model, cost in costs.items():
        mean = cost.mean()
        table[model] = (
            mean.encrypt_ms, mean.aggregate_ms, mean.decrypt_ms, cost.rss_rise_mb.max(),
            mean.plain_bytes / 1024, mean.encrypted_bytes / 1024, mean.encrypted_bytes / mean.plain_bytes,
        )  # fmt: skip
    table = _versus(
        pd.DataFrame(table, index=paper.TABLE_4_COLUMNS).T, pd.DataFrame(paper.TABLE_4, index=paper.TABLE_4_COLUMNS).T, 1
    )
    table.insert(0, "Values per client", [_span(cost.dimension) for cost in costs.values()])
    table.insert(1, "Chunks", [_span(cost.chunks) for cost in costs.values()])
    setup = {galois: _in_fresh_process(_measure_setup_memory, config, galois) for galois in (True, False)}
    errors = ", ".join(f"{model} {cost.relative_error.mean():.1e}" for model, cost in costs.items())

    distances, gaps = _plain_versus_encrypted(config, data)
    distances.to_csv(out / "divergence_per_round.csv", index_label="round")
    gaps.to_csv(out / "plain_vs_encrypted_metrics.csv", index_label="model")
    first, last = distances.iloc[0], distances.iloc[-1]
    return (
        f"## Table IV: cost of CKKS per round (K = {config.clients} clients)\n\n{_markdown(table, 'Model')}\n\n"
        f"* One-time memory for the context and the keys: {setup[True]:.0f} MB with Galois keys (85 MB), "
        f"{setup[False]:.0f} MB without. Aggregation never rotates a ciphertext, so it does not need them.\n"
        f"* Mean relative error of the decrypted sum: {errors} (1e-7).\n"
        f"* Relative distance between the parameters of a plaintext and of an encrypted MLP, same seed: "
        f"{first['Fed. MLP']:.1e} after the first round, {last['Fed. MLP']:.1e} after the last one (2.9e-9, 3.7e-1). "
        f"For the LR: {first['Fed. LR']:.1e} then {last['Fed. LR']:.1e}.\n\n"
        f"Encrypted minus plaintext metrics, one run each:\n\n{_markdown(gaps.map('{:+.4f}'.format), 'Model')}\n"
    )


def stability(config: Config, data: Dataset, out: Path) -> str:
    """Table V: repeated FL+HE runs. The seed never changes, so CKKS noise is the only source of variation."""
    parts = partition_iid(data.y_train, config.clients, config.seed)
    runs = pd.DataFrame(
        {"model": model, "run": run}
        | evaluate(data.y_test, federated_scores(model, data, parts, config, CKKSAggregator(config.ckks)))
        for model in ("Fed. MLP", "Fed. RF")
        for run in range(config.experiments.stability_runs)
    )
    runs.to_csv(out / "table5_stability_runs.csv", index=False)
    grouped = runs.groupby("model", sort=False)[list(METRICS)]
    mean, std = grouped.mean(), grouped.std()
    table = pd.DataFrame(
        {
            model: [
                f"{mean.loc[model, m]:.3f} ± {std.loc[model, m]:.3f} ({p_mean:.3f} ± {p_std:.3f})"
                for m, (p_mean, p_std) in published.items()
            ]
            for model, published in paper.TABLE_5.items()
        },
        index=METRICS,
    )
    title = f"## Table V: {config.experiments.stability_runs} FL+HE runs, same seed, mean ± sample std"
    return f"{title}\n\n{_markdown(table, 'Metric')}\n"


def noniid(config: Config, data: Dataset, out: Path) -> str:
    """Table VI: Dirichlet label skew across the clients."""
    y = data.y_train
    scenarios = {"IID": partition_iid(y, config.clients, config.seed)}
    for alpha in config.experiments.dirichlet_alphas:
        scenarios[f"alpha={alpha}"] = partition_dirichlet(y, config.clients, alpha, config.seed)

    results, traces, prevalences = {}, {}, []
    for scenario, parts in scenarios.items():
        prevalences.append(f"* {scenario}: " + ", ".join(f"{100 * y[part].mean():.1f}%" for part in parts))
        for model in FEDERATED:
            trace: list[float] = []

            def record_auc(network: Network, theta: np.ndarray, trace: list[float] = trace) -> None:
                trace.append(evaluate(data.y_test, network.predict(theta, data.X_test))["ROC-AUC"])

            scores = federated_scores(model, data, parts, config, CKKSAggregator(config.ckks), record_auc)
            results[scenario, model] = evaluate(data.y_test, scores)
            if trace:
                traces[f"{scenario} {model}"] = trace
    results = pd.DataFrame(results).T
    results.to_csv(out / "table6_noniid.csv", index_label=["scenario", "model"])
    pd.DataFrame(traces).to_csv(out / "noniid_auc_per_round.csv", index_label="round")

    table = _versus(results, pd.DataFrame(paper.TABLE_6, index=METRICS).T)
    table.index = [f"{scenario}, {model}" for scenario, model in table.index]
    newline = "\n"
    return (
        f"## Table VI: label skew across the clients, CKKS on\n\n{_markdown(table, 'Scenario')}\n\n"
        f"Share of attacks in each client's data:\n\n{newline.join(prevalences)}\n"
    )


EXPERIMENTS: dict[str, Callable[[Config, Dataset, Path], str]] = {
    "compare": compare,
    "threshold": threshold,
    "overhead": overhead,
    "stability": stability,
    "noniid": noniid,
}


def _in_fresh_process(function: Callable, *args):
    """Memory growth is only meaningful in a process that has not allocated anything comparable before."""
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(function, args)


def _measure_costs(config: Config, model: str) -> pd.DataFrame:
    data = load(config.seed, config.test_size)
    aggregator = CKKSAggregator(config.ckks)
    federated_scores(model, data, partition_iid(data.y_train, config.clients, config.seed), config, aggregator)
    return pd.DataFrame(map(asdict, aggregator.costs))


def _measure_setup_memory(config: Config, galois_keys: bool) -> float:
    process = psutil.Process()
    before = process.memory_info().rss
    keys = KeyHolder(config.ckks, galois_keys)
    after = process.memory_info().rss
    del keys  # kept alive until here, so that the keys are counted
    return (after - before) / 2**20


def _plain_versus_encrypted(config: Config, data: Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same seed with and without CKKS: ||difference|| / ||plaintext|| of the parameters after each round, and
    differences of the final metrics."""
    parts = partition_iid(data.y_train, config.clients, config.seed)
    distances, gaps = {}, {}
    for model in FEDERATED:
        metrics, trajectories = [], []
        for aggregator in (CKKSAggregator(config.ckks), PlainAggregator()):
            trajectory: list[np.ndarray] = []
            scores = federated_scores(
                model, data, parts, config, aggregator, lambda _, theta, t=trajectory: t.append(theta)
            )
            metrics.append(pd.Series(evaluate(data.y_test, scores)))
            trajectories.append(trajectory)
        gaps[model] = metrics[0] - metrics[1]
        if trajectories[0]:  # the forest has no parameter vector
            distances[model] = np.linalg.norm(np.subtract(*trajectories), axis=1) / np.linalg.norm(trajectories[1], axis=1)
    return pd.DataFrame(distances), pd.DataFrame(gaps).T


def _versus(reproduced: pd.DataFrame, published: pd.DataFrame, decimals: int = 3) -> pd.DataFrame:
    """Cells "reproduced (published)", or "reproduced" alone where the paper gives no value."""
    published = published.reindex(index=reproduced.index, columns=reproduced.columns)
    cells = reproduced.map(lambda value: f"{value:,.{decimals}f}")
    return cells.where(published.isna(), cells + published.map(lambda value: f" ({value:,.{decimals}f})"))


def _span(values: pd.Series) -> str:
    low, high = values.min(), values.max()
    return f"{low:,}" if low == high else f"{low:,}-{high:,}"


def _markdown(table: pd.DataFrame, index_name: str) -> str:
    rows = [[index_name, *table.columns], ["---"] * (len(table.columns) + 1)]
    rows += [[index, *row] for index, row in zip(table.index, table.to_numpy())]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)
