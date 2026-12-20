# Revision log — IEEE IoT-J reviewer objections

All experiments: WUSTL-EHMS-2020, 5-fold episode-grouped (leakage-free) split, seed 42 unless noted. Raw CSVs under
`results/contributions/`. Rule: no cherry-picking; negative results kept; manuscripts updated only after all results
are final.

Order of work (as instructed by the author):
1. Protocol fix + nested CV (no leakage) — objections #2, #3
2. Fair hyper-parameter optimization of competing DL models — #6
3. Decentralize preprocessing — #4
4. CKKS reproducibility: math + experiment — #8
5. Multi-seed re-runs + stronger statistics — #5
6. Operational costs (latency, memory, CPU, communication, enc/dec) — #7
Plus: synthetic independent-validation scenario — #1

---

## #2 Data leakage — RESOLVED (code)

**Bug found.** `features.temporal_features` rolled over the *whole* frame before the train/test split. With
`temporal_long = 200`, the long-run-median window spanned ~8 episodes, so a train flow near an episode start could include
flows from a test episode in its window (and vice versa) — a real, if subtle, cross-partition leak.

**Fix.** `contributions._temporal` now computes the causal temporal features *within each partition* (train rows among
train rows in frame order, test rows among test rows), so no window ever crosses the train/test boundary. Proven by two
tests (`tests/test_contributions.py`): perturbing a test flow never moves any train flow's features; per-partition rows
land on the correct indices.

**Impact (c2, 5-fold, enriched spoofing ROC-AUC): small — the gain is NOT a leakage artifact.**

| model   | before (leaky) | after (fixed) |
|---------|----------------|---------------|
| Fed. LR | 0.932          | 0.932         |
| Fed. RF | 0.910          | 0.909         |
| Fed. MLP| 0.876          | 0.861         |

Recall@1%FPR after fix: LR 0.417, RF 0.269, MLP 0.324. Reported spoofing-AUC range becomes **0.86–0.93** (was 0.88–0.93).

---

## #3 Hyper-parameter selection bias — RESOLVED

**Nested cross-validation** (`contributions.nested`, CSV `c7_nested.csv`): the temporal window (∈{3,5,10,20,50}) and the
decision threshold are chosen on 3 inner episode-folds of each outer-train set; the outer test is untouched during
selection. `splits.inner_folds` provides the leakage-free inner folds.

**Result.** Window 10 is selected in **all 5 outer folds for all 3 models**, and the bias-free nested estimate equals the
fixed-window result:

| model   | windows picked | AUC Spoofing (nested) | Recall@1%FPR | F1 |
|---------|----------------|-----------------------|--------------|-----|
| Fed. LR | 10/10/10/10/10 | 0.932 | 0.417 | 0.788 |
| Fed. MLP| 10/10/10/10/10 | 0.861 | 0.324 | 0.751 |
| Fed. RF | 10/10/10/10/10 | 0.909 | 0.269 | 0.752 |

So w=10 was not a biased choice.

---

## #6 Fair model comparison — RESOLVED (negative result kept)

The competing DL models (GRU/LSTM/1D-CNN/TCN) now get a per-fold hyper-parameter search over capacity (32/64) and
learning rate (1e-3/3e-3), selected on an inner validation split (never the test set), then retrained on full train for
40 epochs. Chosen configs logged in `c5_baselines_hparams.csv`.

**Result (5-fold spoofing ROC-AUC): the tuned DL models still lose decisively.**

| model              | AUC Spoofing | Recall@1%FPR | params | train (s) |
|--------------------|--------------|--------------|--------|-----------|
| GRU (tuned)        | 0.718 | 0.048 | 6081  | 2.0  |
| LSTM (tuned)       | 0.647 | 0.041 | 17870 | 9.0  |
| 1D-CNN (tuned)     | 0.711 | 0.059 | 15630 | 6.6  |
| TCN (tuned)        | 0.654 | 0.020 | 5620  | 12.3 |
| XGBoost (enriched) | 0.932 | 0.435 | 200   | 0.3  |
| Ours: enriched+LR  | 0.932 | 0.417 | 82    | 0.4  |
| Ours: enriched+MLP | 0.861 | 0.324 | 7361  | 1.2  |

A fair search did not close the gap (it even moved the DL numbers slightly vs the untuned 0.68–0.76). The hand-made
causal statistics expose a signal the end-to-end sequence models do not extract from raw windows at this data scale:
representation, not architecture.

---

## #4 Decentralized preprocessing — RESOLVED

`contributions.decentralized` (CSV `c8_decentralized.csv`). No raw client samples are pooled at any preprocessing step.

- **Feature scaler** from per-client sufficient statistics (sum, sum-of-squares, count): matches the pooled scaler to
  **9.0e-10** (floating-point error) — mean and variance are additive, so this rides the same CKKS sum as the model
  updates. Exact.
- **Class weights** from per-client class counts: **0.0** deviation from pooled. Exact.
- Consequently LR and MLP are numerically unchanged.
- **RF split thresholds** (the only approximation): per-client quantiles averaged across clients give spoofing ROC-AUC
  **0.910** vs **0.909** pooled (5-fold mean) — no meaningful loss.

Residual: only sums, counts and quantile values are exchanged, all additive. (Full end-to-end privacy would still require
these aggregations themselves to run under encryption in a real deployment; the point here is that no step needs pooled
raw data.)

---

## #8 CKKS reproducibility — RESOLVED (math + experiment)

`contributions.reproducibility` (CSV `c9_reproducibility.csv`).

**Lemma.** Round each client update to grid step Δ=2^-b (every value an integer multiple of Δ). The plaintext sum S over
K clients is then an integer multiple of Δ. CKKS returns S+e with |e|≤δ. Rounding back to the grid recovers S exactly iff
|e|<Δ/2, i.e. **δ < 2^-(b+1)**. Too fine a grid (large b) breaks it.

**Experiment (b sweep, realistic enriched-MLP update, K=5).** Measured CKKS noise δ≈1.6–2.2e-8 (≈constant). The predictor
`δ<Δ/2` matches the observed `bit_identical` on EVERY row. Break point: b=24 reproducible, b=26 not (Δ/2=7.4e-9<δ).
Predicted boundary b≤⌊log2(1/δ)-1⌋≈24 — matches.

**Choice of b=20:** noise 1.96e-8 vs half-step 2^-21=4.77e-7 → ~24× margin; reproducible with wide safety margin while
keeping ~6 decimal digits of model precision.

---

## #5 Multi-seed robustness + stronger statistics — RESOLVED

`contributions.multiseed` (CSV `c10_multiseed.csv`): 5 seeds x 5 folds = 25 paired measurements per model (fold split,
client partition, FedAvg init all vary).

| model   | enriched AUC (mean±std) | improvement | 95% CI | paired-t p | Wilcoxon p |
|---------|-------------------------|-------------|--------|------------|------------|
| Fed. LR | 0.929±0.022 | +0.283 | [0.265, 0.301] | 3.7e-21 | 6.0e-08 |
| Fed. RF | 0.898±0.029 | +0.158 | [0.148, 0.168] | 1.5e-21 | 6.0e-08 |
| Fed. MLP| 0.869±0.046 | +0.272 | [0.250, 0.293] | 5.0e-19 | 6.0e-08 |

Gain stable across seeds; the Wilcoxon test is now **6.0e-8** (no longer floored at 0.0625 as in the single-seed n=5
table). Multi-seed enriched means agree with the single-seed C2 numbers (0.932 / 0.909 / 0.861).

---

## #7 Operational cost profile — RESOLVED

`contributions.opcost` (CSV `c11_opcost.csv`). Single-threaded, 25 FedAvg rounds, 5 clients. Feature extraction 3.22
us/flow.

| metric | LR (enriched) | MLP (enriched) |
|--------|---------------|----------------|
| Params | 82 | 7361 |
| Model memory (KB) | 0.6 | 57.5 |
| Inference (us/flow) | 0.01 | 0.11 |
| Ciphertext/round/client (KB) | 324 | 647 |
| Payload inflation (x) | 505.3 | 11.3 |
| Total upload (MB, 25 rounds x 5 clients) | 39.5 | 79.0 |
| Encrypt/round (ms) | 8.0 | 17.9 |
| Aggregate/round (ms) | 0.2 | 0.3 |
| Decrypt/round (ms) | 0.8 | 1.7 |
| Peak RSS rise/round (MB) | 9.4 | 4.6 |
| CKKS rel. error | 2.1e-9 | 2.5e-9 |

Honest note: the 82-parameter LR wastes most of a CKKS ciphertext slot block, so its payload inflation (505x) is far worse
than the MLP's (11.3x) — small models are communication-inefficient under CKKS. Detection latency + false-positive load
are in C6.

---

## #1 Generalization — ADDRESSED by a synthetic independent-validation scenario (user-approved)

No public dataset pairs network flows + biometrics under physiological spoofing (systematic search). With the author's
approval, a transparent, seeded synthetic scenario (`flhe/synthetic.py`, experiment `contributions.synthetic`, CSV
`c12_synthetic.csv`) tests whether the C2 *mechanism* transfers to a different data-generating process: real WUSTL normal
flows + synthetic physiological-spoofing bursts injected into the network *timing* dynamics only (biometrics untouched),
10.5% attack flows. Generator fixed before detection measured.

**Result — the mechanism generalizes (spoofing ROC-AUC, 5-fold leakage-free):**

| model | base | enriched |
|-------|------|----------|
| Fed. LR | 0.642 | 0.894 |
| Fed. RF | 0.893 | 0.922 |
| Fed. MLP| 0.713 | 0.905 |

The temporal features add large signal (LR +0.25, MLP +0.19) on independently-generated data. (Honest caveat kept: RF's
histograms already pick up some per-flow signal from the load perturbation, base 0.893; and this is synthetic data, not a
real second measurement — it validates the mechanism, not the exact numbers.)

---

## Propagation of the leakage fix (reran all temporal-dependent experiments)

After the per-partition feature fix, reran: temporal(c2), ablation(c5_window/groups/sig), exact(c4), operational(c6),
baselines(c5, tuned), plus diagnosis(c1) and leakage(c3) for a consistent REPORT. `generalize`(c3) uses only raw flow
features of the 2nd dataset (no temporal) and is unaffected; it was not rerun (IoMT-TrafficData not present on this
machine), its CSV stands.

Key post-fix numbers now used in the manuscripts:
- C2 enriched spoofing AUC: LR 0.932, RF 0.909, MLP 0.861 (range 0.86–0.93). Recall@1%FPR: LR 0.417, RF 0.269, MLP 0.324.
- C2 single fold robustness (enriched MLP): IID 0.927, non-IID(α=0.5) 0.894, CKKS 0.907.
- C5 window: peak at 10 for all models; recall@1%FPR at w=10 = (LR 0.42, RF 0.27, MLP 0.32).
- C4: grid CKKS = grid plaintext (bit-identical) True; enriched AUC(grid) 0.940; payload inflation 11.3x (base 18.5x).
- C6 non-IID 5 folds: LR 0.932±0.017→0.929±0.015; MLP 0.861±0.053→0.852±0.060. Latency: 98% episodes detected, median 1 flow.
- All tables regenerated EN+FR; EN/FR figures regenerated.

---

## Manuscripts updated (after all results final)

Both `paper/main.tex` (EN, 9 pp.) and `paper/main-fr.tex` (FR, 10 pp.) updated and recompiled clean (0 errors, 0 serious
overfull, all citations/refs/eqrefs resolved). New sections C7–C12 + the CKKS reproducibility lemma (Eq. 1) added; abstract,
intro, C2/C5/C6 numbers refreshed to the post-leakage-fix values; threats-to-validity and conclusion revised. All tables
regenerated EN (`tables/`) + FR (`tables-fr/`); EN+FR figures regenerated. 34 pytest tests pass (+2 leakage tests).

### Objection status summary
| # | objection | status |
|---|-----------|--------|
| 1 | generalization / 2nd dataset | ADDRESSED via synthetic scenario (C12); real 2nd dataset remains a stated gap |
| 2 | data leakage | RESOLVED (per-partition features + 2 tests; impact ≤0.015 AUC) |
| 3 | hyper-parameter selection bias | RESOLVED (nested CV, C7; window 10 picked in all folds) |
| 4 | partial privacy / preprocessing | RESOLVED (decentralized, C8; residual: aggregations themselves not yet under enc.) |
| 5 | statistical robustness | RESOLVED (5 seeds, C10; Wilcoxon 6e-8) |
| 6 | fair model comparison | RESOLVED (tuned DL, C5; still lose, negative result kept) |
| 7 | operational feasibility | RESOLVED (latency/memory/comm/enc-dec, C11) |
| 8 | CKKS reproducibility | RESOLVED (lemma + sweep, C9; predictor matches every row; b=20 justified) |

---

## Second real-network controls added (C3 strengthened)

To address the "single dataset" objection, the per-attack difficulty control was executed on two further **real** IoMT
networks (no fabrication). Both are network-only (no biometrics), so they confirm the *specificity* of WUSTL physiological
spoofing rather than replicating C2 — a genuine flow+biometrics+spoofing second dataset does not exist publicly
(independently confirmed by lui2025, arXiv:2506.17329: WUSTL is the only such public set).

- **IoMT-TrafficData** (official Zenodo 8116338, `ML-Based IDS IoMT.zip` -> `IP-Based Flows Dataset.csv`, 3.24M flows,
  8 attack families): every family caught at recall >= 0.934 (arpspoofing lowest), AUC >= 0.986.
  CSV: `results/contributions/c3_generalize.csv`.
- **CICIoMT2024** (UNB, WiFi_and_MQTT test CSVs, 5 coarse families): every family AUC ≥ 0.966; ARP spoofing hardest at
  the default threshold (recall 0.75 LR / 0.80 MLP) but still clearly separable (AUC 0.97–0.99).
  CSV: `results/contributions/c3_generalize_ciciomt.csv`.

Neither shows a stealthy, flow-invisible attack like WUSTL spoofing (base AUC 0.59–0.74). New loaders in
`contributions.py` (`_load_iomt_merged`, `_load_ciciomt`, `_ciciomt_family`), auto-detected by `generalize`; unit test
`test_ciciomt_family_mapping`. Both manuscripts (EN/FR) updated: C3 control now cites two real networks + a CICIoMT2024
table (`tab:ciciomt`). Compile clean (EN 9 pp., FR 10 pp.); 35 tests pass.

**Residual (unchanged):** this does NOT close the core objection (no second dataset *with physiological spoofing*); it
strengthens specificity across real IoMT networks. The honest gap remains as stated in Threats to validity.

---

## Reframing: "physiological spoofing" -> network-layer MITM spoofing (title + both manuscripts)

Triggered by an integrity check (`results/revision/wustl_label_semantics.md`): the WUSTL-EHMS-2020
**Spoofing** class is a network-layer man-in-the-middle attack, NOT a falsification of physiological
readings. Evidence, from the released data: biometric-only ROC-AUC 0.576 for Spoofing (~chance),
negligible effect sizes (Cohen's d mostly < 0.1), 40.9% of Spoofing biometric tuples are exact
duplicates of benign readings, and the labels are derived by the dataset authors from the attacker's
`SrcMac` (network origin, not payload content). Data Alteration perturbs biometrics a little more
(biometric-only AUC 0.723) but is trivially caught by network features (AUC 0.997).

**Action (approved by the lead author, 2026-12-20):** new title "Beyond the Recall Ceiling: Temporal
Flow Features for Federated Detection of Man-in-the-Middle Spoofing in the Internet of Medical Things".
Both manuscripts (EN/FR) reframed throughout: abstract (now citation-free, 245 words), intro, threat
model (grounded in the SrcMac labels and the in-paper near-chance biometric AUC), C1 novelty softened
against Lui et al. [11] (which already reports per-attack scores), honest wording "difficult to detect
from individual flows" (never "invisible"), synthetic scenario and controls relabelled. README and
source docstrings/report-strings synchronized. FL + CKKS kept as major contributions.

**No experimental result was changed** by this reframe; only wording/interpretation. A new verifier,
`paper/check_consistency.py`, confirms all 16 headline numbers in the manuscripts match the CSVs
(including the correction of two stale README figures: enriched spoofing AUC 0.86-0.93 not 0.88-0.93,
and recall@1%FPR "more than doubles" x2.1-x2.8, not "triples").

**Primary-source caveat:** the original Hady 2020 paper could not be retrieved to cite a specific
"Section III-B" (cse.wustl.edu timed out; IEEE returned HTTP 418; ResearchGate 403). The attack
semantics are therefore grounded in the dataset's SrcMac-derived labels + the empirical analysis
above + Lui et al. [11], and Hady 2020 is cited generally. Resolve by obtaining the PDF via
institutional access.
