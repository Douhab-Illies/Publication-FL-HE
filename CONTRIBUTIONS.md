# Contributions and result → source map

Every headline result in the manuscripts is produced by a command in this repository and written to a file under
`results/` or `testbed/results/`. This table is the correspondence: claim → command → output file → where it appears.
Exact numeric values are asserted against these files by [`paper/check_consistency.py`](paper/check_consistency.py)
(23 checks); that script, not this document, is the source of truth for the numbers.

Run a single contribution with `flhe contrib <name>`, or all with `flhe contrib`. Outputs land in
`results/contributions/` (summary in its [`REPORT.md`](results/contributions/REPORT.md)).

## Journal contributions

| # | Claim (short) | Command | Output file(s) | Manuscript |
| --- | --- | --- | --- | --- |
| C1 | The recall ceiling is two attacks, not one: Data Alteration is trivially caught; MITM Spoofing is the hard case. | `flhe contrib diagnosis` | `c1_diagnosis.csv` | §diagnosis |
| C2 | **Main.** Causal temporal flow features recover spoofing (ROC-AUC lift, recall@1%FPR more than doubles); it is the information, not the architecture. | `flhe contrib temporal` | `c2_temporal_folds.csv`, `c5_spoofing_recall.{png,pdf}` | §temporal, Fig. spoofing recall |
| C3 | Leakage audit + leakage-free protocol: `Flgs=M` and `Packet_num` leak; split kind decides the headline. | `flhe contrib leakage` | `c3_leaking_features.csv`, `c3_split_inflation.csv` | §leakage |
| C3′ | External controls: other IoMT attacks are easy from flow features alone (isolates WUSTL spoofing as the hard case). | `flhe contrib generalize --flows <path>` | `c3_generalize.csv`, `c3_generalize_ciciomt.csv` | §leakage (controls) |
| C4 | Enriched-vector cost drop (×18.5→×11.3) and bit-identical encrypted MLP via fixed-point rounding (numerical, **not** a security claim). | `flhe contrib exact` | `c4_exact.csv` | §cost/encryption |

## Robustness and cost (consolidated as §robust)

| Topic | Command | Output file(s) |
| --- | --- | --- |
| Baselines and hyper-parameters | `flhe contrib baselines` | `c5_baselines.csv`, `c5_baselines_hparams.csv` |
| Feature-group ablation + window-size sweep | `flhe contrib ablation` | `c5_feature_groups.csv`, `c5_window.csv`, `c5_window_curve.{png,pdf}` |
| Significance (Nadeau–Bengio corrected t-test) | `flhe contrib ablation` | `c5_significance.csv` |
| Detection latency, non-IID, threshold sweep | `flhe contrib operational` | `c6_latency.csv`, `c6_noniid.csv`, `c6_threshold.csv` |
| Nested cross-validation | `flhe contrib nested` | `c7_nested.csv` |
| Decentralized (gossip) aggregation | `flhe contrib decentralized` | `c8_decentralized.csv` |
| CKKS reproducibility (δ < Δ/2) | `flhe contrib reproducibility` | `c9_reproducibility.csv` |
| Multi-seed stability | `flhe contrib multiseed` | `c10_multiseed.csv` |
| Operational cost per round | `flhe contrib opcost` | `c11_opcost.csv` |

## External validation (§testbed, sec:c12)

| Claim | Command | Output file(s) | Manuscript |
| --- | --- | --- | --- |
| Independent testbed confirms the network-layer MITM reading on real captured traffic; temporal enrichment replicates C2; FedAvg feasible. | `cd testbed && ./reproduce.sh` | `testbed/results/exp2_testbed.csv`, `testbed/results/exp2_fedavg.json`, `testbed/results/RESULTS.md` | §testbed (sec:c12), Table tab:testbed |

The manuscript table is regenerated from the CSV by `paper/make_testbed_table.py` (no hand-typed cells).

### Superseded

`flhe contrib synthetic` → `c12_synthetic.csv` was an earlier, purely synthetic validation of C2. The manuscript's
external-validation section now cites the **testbed** (real captured traffic) instead. The command and CSV are kept for
provenance; they are no longer cited by either manuscript.
