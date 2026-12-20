"""Empirical check of what the WUSTL-EHMS-2020 'Spoofing' / 'Data Alteration' labels mean.

Question: does the attack actually falsify the 8 biometric VALUES, or is the label just a
network-origin marker (derived from SrcMac) with physiologically-normal readings?

Method: compare biometric and network feature distributions across the three classes, and
measure how separable each class is from normal using biometrics-only vs network-only models.
No modification of data; read-only. Run with -I; CSV path passed as argv[1].
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

BIO = ["Temp", "SpO2", "Pulse_Rate", "SYS", "DIA", "Heart_rate", "Resp_Rate", "ST"]
NET = ["SrcBytes","DstBytes","SrcLoad","DstLoad","SIntPkt","DIntPkt","SIntPktAct","SrcJitter","DstJitter",
       "sMaxPktSz","dMaxPktSz","sMinPktSz","Dur","TotPkts","TotBytes","Load","Loss","pLoss","pSrcLoss","pDstLoss","Rate"]
CAT = "Attack Category"

df = pd.read_csv(sys.argv[1], low_memory=False)
print("rows:", len(df), "| cols:", df.shape[1])
print("class counts:\n", df[CAT].value_counts().to_string())
print()

def cliffs_delta(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    # P(a>b) - P(a<b) via rank; subsample for speed if huge
    if len(a) > 4000: a = np.random.default_rng(0).choice(a, 4000, replace=False)
    if len(b) > 4000: b = np.random.default_rng(1).choice(b, 4000, replace=False)
    gt = sum((a[:,None] > b[None,:]).sum(1)); lt = sum((a[:,None] < b[None,:]).sum(1))
    return (gt - lt) / (len(a)*len(b))

normal = df[df[CAT] == "normal"]
for attack in ["Spoofing", "Data Alteration"]:
    atk = df[df[CAT] == attack]
    if len(atk) == 0:
        print(f"!! no rows labelled {attack!r}; present labels:", df[CAT].unique()); continue
    print(f"=== {attack}  (n={len(atk)})  biometric value shift vs normal ===")
    print(f"{'feature':12} {'normal_mean':>12} {'atk_mean':>12} {'cohen_d':>9} {'cliff_delta':>12} {'KS_p':>10}")
    for col in BIO:
        n = pd.to_numeric(normal[col], errors="coerce").dropna()
        a = pd.to_numeric(atk[col], errors="coerce").dropna()
        pooled_sd = np.sqrt((n.std()**2 + a.std()**2) / 2) or 1.0
        d = (a.mean() - n.mean()) / pooled_sd
        ks = stats.ks_2samp(n, a)
        print(f"{col:12} {n.mean():12.3f} {a.mean():12.3f} {d:9.3f} {cliffs_delta(a,n):12.3f} {ks.pvalue:10.2e}")
    print()

# Separability: biometrics-only vs network-only, normal vs each attack (5-fold AUC, scaled on train only)
print("=== separability (5-fold ROC-AUC, scaler fit on train only) ===")
for attack in ["Spoofing", "Data Alteration"]:
    sub = df[df[CAT].isin(["normal", attack])].copy()
    if sub[CAT].nunique() < 2: continue
    y = (sub[CAT] == attack).to_numpy(int)
    for name, cols in [("biometrics-only", BIO), ("network-only", NET)]:
        X = sub[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(float)
        aucs = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(sc.transform(X[te]))[:,1]))
        print(f"  normal vs {attack:16} {name:16} AUC = {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")

# Replay check: how many attack biometric tuples exactly equal some normal tuple?
print("\n=== exact-duplicate biometric tuples (replay signature?) ===")
normal_set = set(map(tuple, normal[BIO].round(6).to_numpy()))
for attack in ["Spoofing", "Data Alteration"]:
    atk = df[df[CAT] == attack]
    if len(atk) == 0: continue
    tup = list(map(tuple, atk[BIO].round(6).to_numpy()))
    dup = sum(t in normal_set for t in tup)
    print(f"  {attack:16}: {dup}/{len(tup)} ({100*dup/len(tup):.1f}%) biometric tuples also appear among normal flows")
