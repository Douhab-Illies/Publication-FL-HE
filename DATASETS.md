# Datasets

Four data sources are used. One is the primary benchmark, two are external controls, one is an independent testbed
built for this revision. None of the large files is versioned in git; each is downloaded or regenerated on demand.

## 1. WUSTL-EHMS-2020 — primary benchmark

Real enhanced-healthcare-monitoring testbed data: network flows joined with patient biometrics, with a network-layer
man-in-the-middle **Spoofing** attack and a **Data Alteration** attack.

- Fetched by `flhe download` into `data/wustl-ehms-2020.csv` (3,946,888 bytes; 16,318 flows; 2,046 attacks),
  verified by SHA-256 `8359da96154fa60247df9d75e52d232077acb9886c09c36de2a0aaaee6cf2c25`.
- Source: <https://www.cse.wustl.edu/~jain/ehms/index.html> (Internet Archive fallback).
- Reference: Hady, Ghubaish, Salman, Unal, Jain, "Intrusion Detection System for Healthcare Systems Using Medical
  and Network Data: A Comparison Study," *IEEE Access*, vol. 8, pp. 106576–106584, 2020.
- Detail: [`data/README.md`](data/README.md).

**Grounding finding (drives the manuscript's reframe).** WUSTL "Spoofing" is a network-layer MITM attack whose labels
follow the attacker's source MAC, **not** a falsification of the biometric values: a biometrics-only classifier reaches
ROC-AUC ≈ 0.576 (near chance), and 40.9% of the Spoofing biometric tuples are exact duplicates of normal readings. The
manuscript detects it as a network attack, and the testbed (source 4) confirms this on independent traffic.

## 2–3. External network controls (C3, optional)

Two real IoMT **network** datasets, used only as per-attack difficulty controls. Neither carries biometrics, so neither
replicates the stealthy MITM-spoofing case; they show that *other* IoMT attacks are easy from flow features alone, which
isolates WUSTL spoofing as the genuinely hard case. Both are git-ignored and downloaded by hand; see
[`data/README.md`](data/README.md) for exact paths.

- **IoMT-TrafficData** — Zenodo DOI `10.5281/zenodo.8116338`. Areia, Bispo, Santos, Costa (2023).
- **CICIoMT2024** — <https://www.unb.ca/cic/datasets/iomt-dataset-2024.html>. Dadkhah et al. (2024).

Run with `flhe contrib generalize --flows <path>`.

## 4. Independent IoMT testbed — external validation (this revision)

A reproducible Docker testbed that **captures real UDP network traffic** (sensors → MITM gateway → server on a loopback
interface, sniffed with scapy) under four controlled conditions, to validate the detector on traffic the authors
generated independently of WUSTL.

- **The network traffic is real and captured.** The patient biometrics carried inside it are produced by a documented
  **simulator** (`testbed/vitals.py`, an Ornstein–Uhlenbeck random walk). They are clearly labelled simulated and are
  **never** presented as clinical data.
- Four conditions: **A** benign · **B** biometric falsification only · **C** network-timing perturbation only (the MITM
  analog) · **D** both. Committed summary: 30 sessions, 1,993 flow records (1,083 benign / 910 attack), 111 attack
  episodes, 3 seeds.
- Rebuild from scratch: `cd testbed && ./reproduce.sh` (needs Docker). Committed flow tables and results live under
  `testbed/data*/` and `testbed/results/`; the `.pcap` captures are git-ignored.
- Because real packet timing is scheduled by the OS, runs are **statistically equivalent, not bit-identical** across
  seeds. This is reported with 95% confidence intervals, not hidden.
- Detail and honesty caveats: [`testbed/README.md`](testbed/README.md).

### What the testbed shows

| Feature set | What it detects | What it misses |
| --- | --- | --- |
| Network / temporal flow features | network-perturbation conditions C/D (NET-temporal RF recall 0.85 / 0.83) | biometric-only falsification B (recall ≈ 0.01–0.07) |
| Biometric features | some biometric falsification B | network-only perturbation C (recall 0.00 for every model) |

The two feature sets are mirror images — exactly the manuscript's thesis that WUSTL "Spoofing" is detected as a
network-layer MITM attack. Temporal enrichment lifts RF recall@1%FPR from 0.49 to 0.63 on this independent traffic,
replicating contribution C2. Full numbers: [`testbed/results/RESULTS.md`](testbed/results/RESULTS.md).
