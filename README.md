# Temporal Flow Features for Federated Detection of MITM Spoofing in the IoMT

Code and reproducible results for two linked pieces of work:

- **Journal manuscript (under review, IEEE Internet of Things Journal)** — *"Beyond the Recall Ceiling: Temporal Flow
  Features for Federated Detection of Man-in-the-Middle Spoofing in the Internet of Medical Things,"* by **Illies Douhab,
  Osman Salem and Ahmed Mehaoua** (Université Paris Cité; A. Mehaoua also Borelli CNRS UMR 9010 and Dongguan University
  of Technology). Sources in [`paper/`](paper/) (English `main.tex`, French `main-fr.tex`).
- **Prior conference study** it builds on and revises — by **Paul Nabti, Illies Douhab, Osman Salem and Ahmed Mehaoua**,
  presented at **IEEE HealthCom 2026 (not published)**. This repository reproduces it, then diagnoses and extends it.
  Paul Nabti is an author of the conference study and is **not** an author of the journal manuscript.

For how to cite, see [`CITATION.cff`](CITATION.cff). For environment, seeds and the one-command rebuild, see
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). For every data source and its honesty caveats, see [`DATASETS.md`](DATASETS.md).

## The conference reproduction

Five intrusion detectors are compared on WUSTL-EHMS-2020. Three of them are trained
by federated learning over K = 5 clients, and the server only ever adds CKKS ciphertexts:

| Model | Training | What a client encrypts at each round |
| --- | --- | --- |
| Logistic regression | FedAvg, 25 rounds | parameter update, 37 values |
| MLP (64, 32) | FedAvg, 25 rounds | parameter update, 4,481 values in 2 ciphertexts |
| Random forest (15 trees, depth 4) | histogram aggregation, 60 rounds | split counts, 74 to 592 values |
| Linear SVM, Gaussian naive Bayes | centralized baselines | - |

This is a reimplementation written from the paper, not the code that produced its tables. [Fidelity](#fidelity) says
what matches exactly and what does not. A set of [follow-up contributions](#follow-up-contributions) builds on it toward
a new paper.

## Usage

Python 3.11 to 3.14 (TenSEAL has no wheel for later versions yet). `requirements.lock` lists the versions behind the
committed results.

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

flhe download                 # dataset, checked by SHA-256
flhe run                      # everything: about 1 minute on a laptop
flhe run compare noniid       # or only some experiments
pytest
```

| Experiment | Paper | Output in `results/` |
| --- | --- | --- |
| `compare` | Table II, Figures 2-4 | `table2_comparison.csv`, `test_scores.csv`, `fig*.pdf`, `fig*.png` |
| `threshold` | Table III | `table3_threshold.csv` |
| `overhead` | Table IV, Section IV-F | `table4_costs_per_round.csv`, `divergence_per_round.csv`, `plain_vs_encrypted_metrics.csv` |
| `stability` | Table V | `table5_stability_runs.csv` |
| `noniid` | Table VI | `table6_noniid.csv`, `noniid_auc_per_round.csv` |

[`results/REPORT.md`](results/REPORT.md) puts every reproduced number next to the published one. All the
hyper-parameters are in [`configs/paper.yaml`](configs/paper.yaml); pass another file with `--config`.

## Code

```
src/flhe/
  data.py         download, leakage-free features, IID and Dirichlet partitions
  crypto.py       CKKS roles (clients, server, key holder) and the aggregators, plaintext or encrypted
  network.py      LR and MLP in NumPy: one flat parameter vector, forward pass, gradient
  fedavg.py       Eq. (1): local Adam epochs, then aggregation of the updates
  forest.py       Eq. (2): trees grown from aggregated histograms
  baselines.py    centralized SVM and GNB
  experiments.py  Section IV, one function per table
  features.py     C2: causal temporal features
  splits.py       C3: episode / chronological / random splits and the leakage audit
  contributions.py  C1-C4, one function per experiment
  plots.py, metrics.py, config.py, paper.py (published numbers), cli.py
```

## Follow-up contributions

A second line of work, aimed at a journal submission, builds on the reproduced pipeline. Run it with:

```bash
flhe contrib                                      # all, writes results/contributions/REPORT.md
flhe contrib diagnosis temporal                   # or by name
flhe contrib generalize --flows /path/to/IoMT-TrafficData/flows   # the second dataset (optional)
```

Settings live in the `contributions` block of `configs/paper.yaml`. The claims, all on WUSTL-EHMS-2020 unless stated:

* **C1 — the recall ceiling is two attacks, not one** (`diagnosis`). Data Alteration (45% of the attacks) is detected at
  recall ~1.0 by *every* model; MITM Spoofing is caught at only 0.11–0.27 under the leakage-free split. The paper's 0.55–0.60 ceiling is
  essentially the Data Alteration share, not a model property. So the paper's reading — that non-linear capacity is what
  lifts recall — is wrong: the MLP just catches a little more spoofing. No prior WUSTL study reports this split.
* **C2 — causal temporal features recover spoofing** (`temporal`, main contribution). A short rolling window over the
  flow stream (past and current flows only, so it runs online) lifts spoofing ROC-AUC from 0.59–0.74 to **0.86–0.93**
  across LR, RF and MLP, and recall at 1% FPR more than doubles. It holds under a leakage-free split (5-fold, mean ± std),
  under severe non-IID clients and under CKKS. It is the temporal *information*, not the model architecture, that breaks
  the ceiling. Figure: `results/contributions/c5_spoofing_recall.png`.
* **C3 — leakage audit and a leakage-free protocol** (`leakage`, `generalize`). The flag `Flgs=M` alone flags 100% of
  Data Alteration, and `Packet_num` is a counter a tree memorizes under a random split (AUC 0.60 random vs 0.50
  chronological). With both dropped, the *split kind* still decides the headline: random→episode costs the MLP 0.19
  ROC-AUC but the histogram RF only 0.01. A second IoMT dataset (IoMT-TrafficData) is a control: every attack there,
  ARP spoofing included, is caught at recall ≥ 0.93 from flow features alone — confirming that WUSTL's stealthy MITM spoofing is
  the genuinely hard, distinct case.
* **C4 — enriched-vector cost and reproducible encryption** (`exact`). The enriched vector fills the CKKS slots better,
  so its payload tax drops (×18.5 → ×11.3). Rounding every update to a fixed-point grid before encryption makes the
  encrypted MLP **bit-identical** to the plaintext one, fixing the run-to-run variance of the original paper. This is a
  numerical-reproducibility result — rounding alone is **not** a cryptographic (IND-CPA-D) security claim.

**Status.** C1–C4 are verified on WUSTL. The journal open item — an independent replication of C2 on traffic with a
comparable stealthy MITM attack — is addressed by the [testbed](#independent-testbed) below; the two external network
datasets are availability-attack benchmarks and serve only as per-attack difficulty controls.

FedAvg and the forest both call `aggregator.sum(vectors)`. `PlainAggregator` and `CKKSAggregator` are interchangeable,
so two runs with and without encryption differ by nothing else.

## Independent testbed

External validation of C2 on traffic the authors generated independently of WUSTL. A Docker container **captures real
UDP network traffic** — sensors → a man-in-the-middle gateway → a server on a loopback interface, sniffed with scapy —
under four controlled conditions. The biometrics carried inside the packets come from a documented **simulator**
(`testbed/vitals.py`); they are labelled simulated and never presented as clinical data.

```bash
cd testbed && ./reproduce.sh      # needs Docker: capture 3 seeds -> extract -> experiments -> report
```

Conditions: **A** benign · **B** biometric falsification only · **C** network-timing perturbation (MITM analog) · **D**
both. The result mirrors the manuscript's thesis: with network/temporal features the detector catches the
network-perturbation conditions C/D (NET-temporal RF recall 0.85/0.83) but is near-blind to biometric-only
falsification B (recall ≈ 0.01–0.07), while biometric features are the mirror image (recall on C = 0.00). Temporal
enrichment lifts RF recall@1%FPR from 0.49 to 0.63 on this independent traffic, replicating C2. FedAvg is feasible
(ROC-AUC 0.823 vs 0.844 centralised). Because real packet timing is OS-scheduled, runs are statistically equivalent,
not bit-identical; results carry 95% CIs. Full numbers and design: [`testbed/README.md`](testbed/README.md),
[`testbed/results/RESULTS.md`](testbed/results/RESULTS.md).

## Fidelity

**Identical to the paper.** The 36 features, the split, the six metrics of SVM and GNB, the attack prevalences of the
Dirichlet clients (4.9%-35.7% and 0.2%-45.0%), the message sizes, and the payloads (x1119, x149, x18.5).

**Same within about 0.01 in most cells.** LR and RF. The largest gaps are for LR at low thresholds (Table III) and for its
precision under skew (Table VI).

**Same behavior, different draw.** The MLP: see the next section.

**Different.** Timings depend on the machine. The relative error of a decrypted sum is about 1e-8 here, as a ratio of
norms; the paper says about 1e-7 without giving its definition.

The paper leaves some choices open. They were settled as follows:

| Choice | Value | Reason |
| --- | --- | --- |
| Seed | 42, NumPy `default_rng` | the only one tried that gives the published SVM, GNB and Dirichlet figures |
| Dropped numerical columns | the 5 constant ones | gives the 29 numerical features of Section III-A |
| Class weights | from the global class counts | per-client counts contradict Table VI at alpha = 0.5 |
| Adam moments | reset at each round | closest to Table VI at alpha = 0.5 |
| Initialization | zeros (LR), He (MLP) | not stated; usual choices |
| Seeds of the mini-batches, bootstraps and candidate features | derived from 42 | the original scheme could not be recovered |

## Reading the results

* **The MLP is one draw from a distribution.** CKKS noise cannot be seeded, so two encrypted runs with the same seed
  differ: over 30 runs the precision is 0.74 ± 0.09, and the ROC-AUC 0.933 ± 0.002. Five runs, as in Table V, are too
  few to estimate that spread. Set `stability_runs: 30` to check.
* **The forest can be made exactly lossless.** CKKS noise changes a split only when the best candidates are
  exactly tied, as in 93 of the 207 nodes that can be split; the smallest other gap is 100,000 times the noise.
  Decrypted counts are integers up to a tiny error, so rounding them (`round_counts: true`) gives the plaintext forest,
  bit for bit. It is off by default, as in the paper.
* **The server has no secret key.** The paper lets the server decrypt the aggregate. A server able to do that could also
  decrypt each client's update, so decryption is done here by a separate key holder. The numbers do not change.
* **Galois keys are not needed.** They account for most of the 85 MB of setup memory, and additions never use them.

## Limits

The clients are simulated in one process. The feature scaler, the thresholds of the forest and the class weights are
computed on the pooled training set; a real deployment would have to compute them securely too. The threshold sweep is
done on the test set, as in the paper: it describes a trade-off and does not select a threshold.
