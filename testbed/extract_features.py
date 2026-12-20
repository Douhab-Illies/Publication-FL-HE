"""Build the testbed flow dataset from captured packets + independent ground truth.

Input (written by orchestrator.py, under --data):
  packets.csv       session, seq, cap_ts, length, <6 on-wire vitals>   (real capture timestamps)
  ground_truth.csv  session, seq, send_ts, condition, is_attack, attack_type, net_perturbed, bio_falsified

Each flow record aggregates a fixed window of K consecutive packets of one session (ordered by capture
time), mirroring a short Argus-style flow. Network features are computed from the REAL inter-arrival
times and sizes; biometric features are the window means of the on-wire vitals (what a detector sees).
Labels come from the ground truth (majority within the window). Consecutive same-condition attack flows
are grouped into episodes so per-episode detection rate and detection delay can be measured.

Usage:  python extract_features.py --data data --window 8 --out data/testbed_flows.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

VITALS = ["heart_rate", "spo2", "temp", "resp_rate", "sys", "dia"]
NET_COLS = ["n_pkts", "duration", "iat_mean", "iat_std", "iat_cv", "iat_min", "iat_max",
            "rate", "bytes_total", "bytes_mean", "bytes_std"]


def flow_features(ts: np.ndarray, length: np.ndarray) -> dict:
    ts = np.sort(ts)
    iat = np.diff(ts)
    dur = float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0
    iat_mean = float(iat.mean()) if len(iat) else 0.0
    return {
        "n_pkts": len(ts),
        "duration": dur,
        "iat_mean": iat_mean,
        "iat_std": float(iat.std()) if len(iat) else 0.0,
        "iat_cv": float(iat.std() / iat_mean) if iat_mean > 0 else 0.0,  # jitter signature
        "iat_min": float(iat.min()) if len(iat) else 0.0,
        "iat_max": float(iat.max()) if len(iat) else 0.0,
        "rate": float(len(ts) / dur) if dur > 0 else 0.0,
        "bytes_total": float(length.sum()),
        "bytes_mean": float(length.mean()),
        "bytes_std": float(length.std()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--window", type=int, default=8, help="packets per flow record")
    ap.add_argument("--out", default="data/testbed_flows.csv")
    args = ap.parse_args()

    pk = pd.read_csv(f"{args.data}/packets.csv")
    gt = pd.read_csv(f"{args.data}/ground_truth.csv")
    df = pk.merge(gt[["session", "seq", "condition", "is_attack", "attack_type",
                      "net_perturbed", "bio_falsified"]], on=["session", "seq"], how="inner")
    df = df.sort_values(["session", "cap_ts"]).reset_index(drop=True)

    records = []
    for session, g in df.groupby("session", sort=True):
        g = g.reset_index(drop=True)
        for start in range(0, len(g) - args.window + 1, args.window):  # non-overlapping windows
            w = g.iloc[start:start + args.window]
            feats = flow_features(w["cap_ts"].to_numpy(), w["length"].to_numpy())
            for v in VITALS:
                feats[f"bio_{v}"] = float(w[v].mean())
            # majority label within the window
            cond = w["condition"].mode().iloc[0]
            feats.update({
                "session": int(session),
                "start_ts": float(w["cap_ts"].min()),
                "condition": cond,
                "is_attack": int((w["is_attack"].mean() >= 0.5)),
                "attack_type": w["attack_type"].mode().iloc[0],
                "net_perturbed": int((w["net_perturbed"].mean() >= 0.5)),
                "bio_falsified": int((w["bio_falsified"].mean() >= 0.5)),
            })
            records.append(feats)

    out = pd.DataFrame(records).sort_values(["session", "start_ts"]).reset_index(drop=True)

    # group consecutive same-condition attack flows (within a session) into episodes
    out["episode"] = -1
    eid = 0
    for session, g in out.groupby("session", sort=True):
        idx = g.index.to_list()
        prev = None
        cur = -1
        for i in idx:
            row = out.loc[i]
            if row["is_attack"] == 1:
                key = row["condition"]
                if prev != ("atk", key):
                    eid += 1
                    cur = eid
                out.at[i, "episode"] = cur
                prev = ("atk", key)
            else:
                prev = ("benign", None)

    out.to_csv(args.out, index=False)
    n_ep = out[out.episode >= 0]["episode"].nunique()
    print(f"flows={len(out)} benign={int((out.is_attack==0).sum())} attack={int((out.is_attack==1).sum())} "
          f"episodes={n_ep} sessions={out.session.nunique()}")
    print(out["condition"].value_counts().to_string())


if __name__ == "__main__":
    main()
