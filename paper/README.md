# Paper draft

A full draft targeting **IEEE Internet of Things Journal (IoT-J)**, `\documentclass[journal]{IEEEtran}`, covering
contributions C1-C6. The same IEEEtran journal class fits TIFS or Computers & Security, so the venue can be switched
without restructuring. The prose is complete and ready to revise; every number and table comes from the code, so they
cannot drift from the experiments. Compiles clean with `tectonic`: **English `main.tex` = 7 pages, French `main-fr.tex`
= 8 pages.**

> Venue note: the paper was retargeted from IEEE J-BHI to a security/IoT venue because a reviewer critique flagged that
> the biomedical contribution is too thin for J-BHI and, in particular, that the biometric features add nothing to
> spoofing detection (shown in C5) -- which is a clean result for an IoT/security venue but awkward for J-BHI.

**Authors:** Illies Douhab (Université Paris Cité) is lead; Osman Salem and Ahmed Mehaoua are co-authors. Nabti (an
author of the prior paper) is not included, per the lead author's instruction. E-mails are the institutional
`@u-paris.fr` addresses, as in the prior paper. The prior work `nabti2026flhe` was **presented at IEEE HealthCom 2026
(New York, Oct. 2026) but not published**, and is cited "presented at ...". Before submission: confirm co-author
agreement; if HealthCom proceedings later appear, switch that citation to "in Proc." with a DOI.

**C5 (ablation, added in response to review):** `flhe contrib ablation` writes `c5_window.csv`, `c5_feature_groups.csv`
and `c5_significance.csv` plus the figure `c5_window_curve.pdf`. Findings: the temporal window of 10 flows is optimal
(gain from w=3, peak at 10, decays by 50); the spoofing signal lives in the **network temporal dynamics, not the
biometrics** (medical-only AUC ~0.49); the enriched-vs-base gain is +0.17..+0.29 ROC-AUC, paired-t p<=1e-3.

**C5 (deep baselines):** `flhe contrib baselines` writes `c5_baselines.csv`. Centralized GRU/LSTM/1D-CNN/TCN on raw
10-flow windows reach only 0.68-0.76 spoofing AUC, while an 82-parameter LR on the hand-made causal statistics reaches
0.932 (matched by XGBoost) -- it is the representation, not the architecture. Needs `torch` + `xgboost` (the module
`flhe/sequence.py` sets `KMP_DUPLICATE_LIB_OK`/`OMP_NUM_THREADS` before importing torch to avoid the macOS libomp
segfault).

**C6 (operational, added in response to review):** `flhe contrib operational` writes `c6_noniid.csv`, `c6_threshold.csv`
and `c6_latency.csv`. Findings: the gain survives severe non-IID (alpha=0.5) on **all 5 folds** (not one); a threshold
chosen on a validation split (never on test) lifts precision ~0.62 -> ~0.83; and at a 1% FPR budget **every** spoofing
episode is detected, first alarm after a median of 1 flow -- per-flow recall understates per-episode detection.

> CLI note: `flhe` is the console-script entry point. `python -m flhe.cli ...` now also works (a `__main__` guard was
> added to `src/flhe/cli.py`).

**Tables are bilingual:** `python make_tables.py en` -> `tables/`, `python make_tables.py fr` -> `tables-fr/`. The French
manuscript **`main-fr.tex` is written** (babel french, `tables-fr/`, French-labelled figures `*_fr.pdf`) and compiles to
8 pages.

**External validation:** a search found no public dataset pairing network flows with biometrics under a comparable
stealthy MITM spoofing attack (the closest, IoMT-SecAlarmBench, is raw ECG/PPG waveforms -- a different modality). This is
documented honestly in the paper's threats-to-validity, not papered over.

**References:** 31 entries, all verified; the related-work prose was expanded to cite every one (no padding -- unverified
references were not added to inflate the count). Most support literature is peer-reviewed and recent (< 3 years).
Foundational sources kept regardless of age, because they are the origin of a method or dataset: the WUSTL-EHMS-2020
dataset paper (2020), FedAvg (2017), CKKS (2017), secure aggregation (2017), the IND-CPA-D result (2021). TenSEAL is kept
as the software actually used.

## Build

No LaTeX is installed on this machine. Either use [Overleaf](https://overleaf.com) (upload this folder) or install a
toolchain (e.g. MacTeX / TeX Live) and run:

```bash
flhe contrib                 # (re)generate results/contributions/*.csv and the figure
python paper/make_tables.py  # turn the CSVs into paper/tables/*.tex
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Files

```
paper/
  main.tex          the English paper (IEEEtran journal); \input's tables/, \includegraphics the figures
  main-fr.tex       the French paper (babel french); \input's tables-fr/, \includegraphics the *_fr figures
  refs.bib          bibliography (31 verified entries)
  make_tables.py    regenerates tables/*.tex (en) and tables-fr/*.tex (fr) from results/contributions/*.csv
  tables/*.tex      generated English tabulars - do not edit by hand
  tables-fr/*.tex   generated French tabulars - do not edit by hand
```

Figures are pulled straight from `results/contributions/`: `c5_spoofing_recall(.pdf|_fr.pdf)` and
`c5_window_curve(.pdf|_fr.pdf)`.

## Revision (reviewer round 2)

Eight further objections were addressed; full before/after log in `results/revision/revision_log.md`. New CLI experiments
(`flhe contrib <name>`): `nested` (C7, nested CV — no selection bias), `decentralized` (C8, scaler/weights/RF thresholds
without pooling raw data), `reproducibility` (C9, CKKS bit-identity condition δ<2^-(b+1), swept), `multiseed` (C10, 5 seeds
× 5 folds, Wilcoxon off the floor), `opcost` (C11, latency/memory/comm/enc-dec), `synthetic` (C12, independent synthetic
spoofing scenario, module `flhe/synthetic.py`).

**Second-dataset controls (C3).** `flhe contrib generalize --flows <path>` runs per-attack difficulty on another real
IoMT network; it auto-detects the source. Three loaders in `contributions.py`: `_load_iomt_traffic` (a directory of Zeek
per-attack CSVs), `_load_iomt_merged` (a single merged CSV with `traffic`/`is_attack`, e.g. IoMT-TrafficData's flow-level
CSV), and `_load_ciciomt` (CICIoMT2024 per-capture CSVs grouped into coarse families). Place the data under
`data/IoMT-TrafficData/extracted/flows.csv` (Zenodo 10.5281/zenodo.8116338, the "IP-Based Flows Dataset.csv") and
`data/ciciomt2024/extracted/.../attacks/csv/test/` (UNB CICIoMT2024); both are large and git-ignored. Results:
`c3_generalize.csv` (IoMT-TrafficData, 8 families, every attack recall ≥ 0.93) and `c3_generalize_ciciomt.csv`
(CICIoMT2024, 5 families, every family AUC ≥ 0.96). Both confirm the specificity of WUSTL's stealthy MITM spoofing; neither
is a positive replication of C2 (no public second dataset pairs flows with biometrics under a comparable MITM spoofing attack).

**Leakage fix (important):** the causal temporal features were being rolled over the whole frame before the split (the
long-run median spans ~200 flows), a subtle cross-partition leak. `contributions._temporal` now computes them *per
partition*; proven leakage-free by two unit tests. Impact is small (≤0.015 AUC; LR unchanged), so the main result is not a
leakage artifact. All C2/C5/C6 numbers and tables were regenerated after the fix; the reported spoofing-AUC range is now
0.86–0.93.

## Status

C1-C12 are verified on WUSTL-EHMS-2020. The honest open item for a journal is a true replication of C2 on a second
dataset with a comparable stealthy MITM spoofing attack (see the conclusion). Candidates found so far are either availability-attack
benchmarks (IoMT-TrafficData, CICIoMT2024 - used here only as controls) or raw-waveform integrity benchmarks of a
different modality (IoMT-SecAlarmBench, which must be rebuilt from PhysioNet/CinC 2015 and has no FL/HE).
