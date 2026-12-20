# What do the WUSTL-EHMS-2020 "Spoofing" / "Data Alteration" labels mean? (integrity check)

Reviewer objection 1.1 asks whether the term **"physiological spoofing"** is scientifically
justified by the dataset. We answer **empirically, from the data itself**, because the dataset
creators' server (cse.wustl.edu) was unreachable and the source paper (Hady et al., IEEE Access
2020) is paywalled. Reproduce with:

```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python -I \
  results/revision/scripts/wustl_label_semantics.py data/wustl-ehms-2020.csv
```

## What the label is

`src/flhe/data.py` records (and the secondary literature agrees): **the attack label was derived
by the dataset's authors from `SrcMac`** — i.e. it marks packets by their **network origin (the
attacker's device)**, not by any test on the biometric payload. The multiclass column has three
values: `normal` (14 272), `Spoofing` (1 124), `Data Alteration` (922).

## Do the attacks actually change the biometric VALUES?

Biometric shift of each attack class vs. `normal` (effect sizes; KS p-values are significant only
because n is large — read the effect sizes, not the p-values):

### Spoofing (n = 1124) — biometrics essentially unchanged
| feature | normal mean | atk mean | Cohen d | Cliff δ |
|---|---|---|---|---|
| Temp | 26.922 | 26.913 | -0.010 | -0.001 |
| SpO2 | 97.839 | 97.829 | -0.008 | -0.031 |
| Pulse_Rate | 76.453 | 78.098 | 0.220 | 0.164 |
| SYS | 142.865 | 142.948 | 0.011 | 0.002 |
| DIA | 80.067 | 80.567 | 0.091 | 0.018 |
| Heart_rate | 75.359 | 76.659 | 0.189 | 0.124 |
| Resp_Rate | 19.712 | 19.852 | 0.019 | 0.060 |
| ST | 0.257 | 0.263 | 0.050 | -0.021 |

### Data Alteration (n = 922) — biometrics perturbed more (but still small-to-medium)
| feature | normal mean | atk mean | Cohen d | Cliff δ |
|---|---|---|---|---|
| Temp | 26.922 | 26.661 | -0.271 | -0.161 |
| SpO2 | 97.839 | 97.323 | -0.333 | -0.162 |
| Pulse_Rate | 76.453 | 79.233 | 0.370 | 0.217 |
| SYS | 142.865 | 142.443 | -0.059 | -0.102 |
| DIA | 80.067 | 79.941 | -0.022 | -0.052 |
| Heart_rate | 75.359 | 75.279 | -0.011 | -0.044 |
| Resp_Rate | 19.712 | 19.248 | -0.071 | -0.034 |
| ST | 0.257 | 0.264 | 0.074 | 0.056 |

## Separability (5-fold ROC-AUC, scaler fit on train only)

| comparison | biometrics-only | network-only |
|---|---|---|
| normal vs **Spoofing** | **0.576 ± 0.007** | 0.683 ± 0.007 |
| normal vs **Data Alteration** | 0.723 ± 0.023 | **0.997 ± 0.002** |

## Replay signature

- **Spoofing: 40.9 %** of attack biometric tuples are **exact duplicates** of a normal flow's
  biometrics (consistent with a man-in-the-middle that *relays* genuine readings).
- Data Alteration: 22.0 %.

## Conclusion (kept as the finding, negative for the old framing)

1. **"Physiological spoofing" is not justified for WUSTL Spoofing.** Spoofing flows carry
   physiologically-normal biometrics (biometrics-only AUC 0.58 ≈ chance; negligible effect sizes;
   41 % exact-duplicate tuples). WUSTL Spoofing is a **network-layer man-in-the-middle /
   device-impersonation** attack, labelled by `SrcMac`.
2. It is **Data Alteration**, not Spoofing, that modifies the biometric payload more — yet it is
   trivially detected from network features (AUC 0.997).
3. This **reinforces the paper's mechanism result** (the spoofing signal lives in the network
   temporal dynamics, not in per-flow values) but **contradicts the paper's naming and the claim
   that readings are "fabricated."** The title, abstract, and contributions that use
   "physiological spoofing" must be corrected to the dataset-accurate "network-layer spoofing
   (man-in-the-middle)".
