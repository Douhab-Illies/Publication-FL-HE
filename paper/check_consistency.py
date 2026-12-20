#!/usr/bin/env python3
"""Consistency check: every headline number claimed in the manuscripts must match the CSVs in
results/contributions/. Run from the repo root:

    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 .venv/bin/python -I paper/check_consistency.py

Each CLAIM below pairs a short provenance string (where the number appears in main.tex / README) with a
tolerance-checked assertion recomputed from the raw CSV. Exit code is non-zero if any claim fails, so the
check can gate a commit or CI. This is a *verifier*, not a source of numbers: it never writes results.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

P = Path(__file__).resolve().parents[1] / "results" / "contributions"
FAILURES: list[str] = []
OK: list[str] = []


def claim(label: str, got, expected, tol: float = 0.0, *, exact=False) -> None:
    """Record whether a recomputed value matches the manuscript's claim within tol."""
    if exact:
        passed = got == expected
    elif isinstance(expected, tuple):
        lo, hi = expected
        passed = (lo - tol) <= got[0] and got[1] <= (hi + tol) if isinstance(got, tuple) else lo - tol <= got <= hi + tol
    else:
        passed = abs(got - expected) <= tol
    line = f"[{'OK' if passed else 'FAIL'}] {label}: got {got}, claim {expected}" + ("" if passed else f" (tol {tol})")
    (OK if passed else FAILURES).append(line)


def rng(series) -> tuple[float, float]:
    return round(float(series.min()), 3), round(float(series.max()), 3)


# ---- C1: per-attack recall under the leakage-free (episode) split --------------------------------
c1 = pd.read_csv(P / "c1_diagnosis.csv")
ep = c1[c1["split"] == "episode"]
claim("C1 spoofing recall range, episode split (main.tex 0.11-0.27)",
      rng(ep["Recall Spoofing"]), (0.11, 0.27), tol=0.01)
claim("C1 data-alteration recall ~1.0, episode split",
      round(float(ep["Recall Data Alt."].min()), 3) >= 0.99, True, exact=True)

# ---- C2: temporal features, five-fold leakage-free means -----------------------------------------
c2 = pd.read_csv(P / "c2_temporal_folds.csv")
means = c2.groupby(["features", "model"])[["AUC Spoofing", "ROC-AUC", "Recall Spoofing @1% FPR"]].mean()
base, enr = means.xs("base", level="features"), means.xs("enriched", level="features")
claim("C2 enriched spoofing AUC range (main.tex 0.86-0.93)", rng(enr["AUC Spoofing"]), (0.86, 0.93), tol=0.005)
claim("C2 base spoofing AUC range (main.tex 0.59-0.74)", rng(base["AUC Spoofing"]), (0.59, 0.74), tol=0.005)
claim("C2 enriched overall ROC-AUC > 0.92 (main.tex)", round(float(enr["ROC-AUC"].min()), 3) > 0.92, True, exact=True)
ratios = (enr["Recall Spoofing @1% FPR"] / base["Recall Spoofing @1% FPR"])
claim("C2 recall@1%FPR 'more than doubles' (every model x>=2.0)", round(float(ratios.min()), 2) >= 2.0, True, exact=True)
claim("C2 recall@1%FPR NOT 'triples' (no model reaches x3.0)", round(float(ratios.max()), 2) < 3.0, True, exact=True)
claim("C2 enriched recall@1%FPR range (abstract 0.27-0.42)", rng(enr["Recall Spoofing @1% FPR"]), (0.27, 0.42), tol=0.01)

# ---- C3: second-dataset controls -----------------------------------------------------------------
if (P / "c3_generalize.csv").exists():
    g = pd.read_csv(P / "c3_generalize.csv")
    claim("C3 IoMT-TrafficData min recall >= 0.93 (main.tex)", round(float(g["Recall @0.5"].min()), 3) >= 0.93, True, exact=True)
if (P / "c3_generalize_ciciomt.csv").exists():
    gc = pd.read_csv(P / "c3_generalize_ciciomt.csv")
    claim("C3 CICIoMT2024 min AUC >= 0.96 (main.tex combined >=0.96)", round(float(gc["AUC vs normal"].min()), 3) >= 0.96, True, exact=True)

# ---- C4: encrypted-aggregation payload inflation + bit-identity ----------------------------------
if (P / "c4_exact.csv").exists():
    c4 = pd.read_csv(P / "c4_exact.csv").set_index("features")
    inf = c4["Payload inflation (x)"]
    claim("C4 base payload inflation ~18.5x (main.tex)", round(float(inf.loc["base (36)"]), 1), 18.5, tol=0.1)
    claim("C4 enriched payload inflation ~11.3x (main.tex)",
          round(float(inf[[i for i in inf.index if i.startswith("enriched")][0]]), 1), 11.3, tol=0.1)
    claim("C4 grid-rounded CKKS == plaintext for both rows", bool(c4["Grid CKKS = grid plaintext"].all()), True, exact=True)
    claim("C4 naive CKKS != plaintext for both rows", bool((~c4["Naive CKKS = plaintext"]).all()), True, exact=True)

# ---- C11: operational cost -----------------------------------------------------------------------
if (P / "c11_opcost.csv").exists():
    op = pd.read_csv(P / "c11_opcost.csv", index_col=0)
    claim("C11 LR payload inflation ~505x (main.tex)",
          round(float(op.loc["Payload inflation (x)", "LR (enriched)"])), 505, tol=1)
    claim("C11 MLP payload inflation ~11.3x (main.tex)",
          round(float(op.loc["Payload inflation (x)", "MLP (enriched)"]), 1), 11.3, tol=0.1)

# ---- Testbed (sec:c12): independent validation numbers quoted in main.tex / main-fr.tex ----------
T = Path(__file__).resolve().parents[1] / "testbed" / "results"
if (T / "exp2_testbed.csv").exists():
    tb = pd.read_csv(T / "exp2_testbed.csv").set_index(["feature_set", "model"])
    nt_rf, nb_rf = tb.loc[("NET-temporal", "RF")], tb.loc[("NET-base", "RF")]
    claim("Testbed NET-temporal RF recall_C/D (main.tex 0.85/0.83)",
          (round(float(nt_rf["recall_C"]), 2), round(float(nt_rf["recall_D"]), 2)), (0.85, 0.83), tol=0.0)
    claim("Testbed NET-temporal RF recall_B ~0.07 (main.tex)", round(float(nt_rf["recall_B"]), 2), 0.07, tol=0.0)
    claim("Testbed NET-temporal LR recall_B ~0.01 (main.tex)",
          round(float(tb.loc[("NET-temporal", "LR"), "recall_B"]), 2), 0.01, tol=0.0)
    claim("Testbed biometric-only recall_C == 0.00 for every model (main.tex)",
          bool((tb.xs("BIO", level="feature_set")["recall_C"].round(2) == 0.0).all()), True, exact=True)
    claim("Testbed temporal lift RF recall@1%FPR 0.49->0.63 (main.tex)",
          (round(float(nb_rf["recall_at_1pct_fpr"]), 2), round(float(nt_rf["recall_at_1pct_fpr"]), 2)),
          (0.49, 0.63), tol=0.0)
    claim("Testbed temporal lift RF recall_C 0.68->0.85 (main.tex)",
          (round(float(nb_rf["recall_C"]), 2), round(float(nt_rf["recall_C"]), 2)), (0.68, 0.85), tol=0.0)
if (T / "exp2_fedavg.json").exists():
    import json
    fed = json.loads((T / "exp2_fedavg.json").read_text())
    claim("Testbed FedAvg LR 0.823 vs centralised 0.844 (main.tex)",
          (round(fed["fedavg_roc_auc"], 3), round(fed["centralised_roc_auc"], 3)), (0.823, 0.844), tol=0.0)

# ---- report --------------------------------------------------------------------------------------
print("\n".join(OK))
if FAILURES:
    print("\n".join(FAILURES))
    print(f"\n{len(FAILURES)} FAILED, {sum(1 for l in OK if l.startswith('[OK]'))} passed")
    sys.exit(1)
print(f"\nAll {sum(1 for l in OK if l.startswith('[OK]'))} checked claims match the CSVs.")
