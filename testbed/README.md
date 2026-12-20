# Independent IoMT testbed — external validation (reviewer objection #1)

A self-contained testbed that **generates real captured network traffic** for an emulated IoMT
monitoring link under controlled man-in-the-middle (MITM) attacks, then tests *what the flow-based
detector of the paper actually detects*. It is independent of WUSTL-EHMS-2020: different sensors,
different network, different feature extractor, different attacks.

> **Integrity note.** The vital signs are **simulated** (documented stochastic model in `vitals.py`),
> never clinical observations. What is real here is the **network traffic**: sensors, gateway and
> server are co-located processes exchanging real UDP datagrams over the loopback interface, captured
> off the wire with a scapy AF_PACKET sniffer. No result below is tuned on a test fold; negative and
> unfavourable outcomes are reported as-is.

## Why this testbed

Our analysis of WUSTL-EHMS-2020 (`../results/revision/wustl_label_semantics.md`) shows its *Spoofing*
class is a **network-layer MITM attack** (labels derived from the attacker's `SrcMac`), not a
falsification of the physiological readings. No public dataset pairs biometrics with network flows
under a comparable attack, so we build one and separate the two attack axes explicitly.

## Architecture

```
sensors (N simulated patients) --UDP--> gateway (IoMT gateway / MITM) --UDP--> server
                                               |
                               scapy sniffer on 'lo' captures the monitored
                               gateway->server link (dst 9000) to capture.pcap
```

The gateway is the man-in-the-middle, one worker thread per session (a perturbed session's machine-paced
re-release must not distort other sessions' timing). Four **conditions** cross the two attack axes:

| Condition | Biometrics | Network timing | Meaning |
|---|---|---|---|
| A | honest | preserved (jittered) | benign |
| B | falsified payload | preserved | biometric falsification only |
| C | honest | regularised (low jitter) | **network-layer MITM only** |
| D | falsified payload | regularised | both |

Five falsification kinds (point, gradual, replay, continuous, multi-parameter) are spread across the
B/D episodes. Timing perturbation = re-release on a fixed grid (the MITM machine-pacing signature that
mirrors WUSTL). Independent, timestamped **ground truth** is logged by the gateway and joined to the
captured packets on `(session, seq)`.

## Files

| File | Role |
|---|---|
| `vitals.py` | documented physiological simulator + biometric falsification transforms |
| `orchestrator.py` | runs sensors/gateway/server + scapy capture; writes `capture.pcap`, `packets.csv`, `ground_truth.csv` |
| `extract_features.py` | pcap/packets → windowed flow records with network + biometric features, labels, episodes |
| `run_experiments.py` | EXP2: leakage-free session-grouped CV, 4 feature sets × {LR,RF,MLP}, full metrics, FedAvg check |
| `generate_report.py` | emits `results/RESULTS.md` from the CSVs (no hand-typed numbers) |
| `Dockerfile`, `docker-compose.yml` | the capture container (needs `CAP_NET_RAW`) |
| `reproduce.sh` | one command: build → capture (seeds 42/43/44) → extract → experiments → report |

## Reproduce

```bash
cd testbed
./reproduce.sh          # ~5 min: 3 real-time captures + extraction + experiments
# outputs: data*/capture.pcap, data*/testbed_flows.csv, results/exp2_testbed.csv, results/RESULTS.md
```

Because the captured inter-packet timing is **real** (subject to OS scheduling jitter), a fresh run
reproduces the findings *in distribution* — statistically equivalent, not bit-identical. The versioned
`data*/testbed_flows.csv` and `results/` are one realized run; the 95% CIs over sessions and seeds
quantify the run-to-run spread. Re-running `run_experiments.py` on the committed flow CSVs **is**
deterministic.

Or step by step:

```bash
docker compose run --rm testbed            # one capture into ./data (or add --smoke)
../.venv/bin/python -I extract_features.py --data data --out data/testbed_flows.csv
../.venv/bin/python -I run_experiments.py --seeds 42 43 44 --out results
../.venv/bin/python -I generate_report.py
```

## Headline result (see `results/RESULTS.md` for the full table with 95% CIs)

At a fixed **1% false-positive rate**, over 30 patient sessions and 111 attack episodes:

- **The flow/temporal detector keys on the network-layer MITM signature, not on biometric content.**
  Network/temporal features detect the network-perturbation conditions C and D (NET-temporal RF recall
  **0.85 / 0.83**) but are nearly blind to biometric-only falsification B (recall **0.07**; **0.01** for LR).
- **Biometric features are the mirror image**: recall on network-only C is **0.00** for every
  biometric-only model, while they recover some biometric falsification (B).
- **Temporal enrichment helps on the network axis**: RF recall@1%FPR rises 0.487 → 0.629 and recall_C
  0.68 → 0.85 from NET-base to NET-temporal — the paper's C2 mechanism, replicated on fully independent
  real traffic.
- **Federated learning is feasible**: FedAvg of LR over 30 session-clients reaches ROC-AUC 0.823 vs
  0.844 centralised. (CKKS aggregation correctness is bit-exact-validated on WUSTL in contribution C4;
  the feature pipeline is identical here.)
- **Operational honesty**: at 1% FPR the benign flow rate still yields ~47 false alarms/hour, and pure
  biometric falsification needs biometric features (set ALL) to be covered at all.

This is a mechanism-level replication, not a model transfer: the two datasets use different feature
extractors and units, so a model is not carried numerically between them (we do not claim that).
