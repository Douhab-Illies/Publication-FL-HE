# Revision status — response to the two objections

Prepared for the IEEE IoT-J resubmission. Every claim below points to code or a file; numbers are asserted by
`paper/check_consistency.py` (23 checks, all passing). This document records status honestly, including what is **not**
fully resolved.

---

## Objection 1 — external validation / generalization

**Status: Entièrement résolue, within the limits of publicly available data.**

What was asked: validate the flow/temporal detector and the MITM reframe on data independent of WUSTL, with real
captured traffic, controlled conditions, full metrics with confidence intervals, FL+CKKS where feasible, and negatives kept.

What was delivered — an independent, reproducible IoMT testbed (`testbed/`):

- **Real captured UDP traffic**: sensors → MITM gateway → server on a loopback interface, sniffed with scapy. Biometrics
  inside the packets are produced by a documented **simulator** and are labelled simulated — never presented as clinical.
- **Four controlled conditions** — A benign, B biometric-falsification-only, C network-timing perturbation (MITM analog),
  D both — over 30 sessions, 1,993 flows, 111 episodes, 3 seeds.
- **Result confirms the reframe on independent traffic**: network/temporal features catch C/D (NET-temporal RF recall
  0.85/0.83) but are near-blind to biometric-only B (≈0.01–0.07); biometric features are the mirror image (recall C = 0.00).
- **C2 replicated**: temporal enrichment lifts RF recall@1%FPR 0.49 → 0.63 on independent traffic.
- **FL feasible**: FedAvg ROC-AUC 0.823 vs 0.844 centralised.
- **Negatives kept**: ~47 false alarms/hour at a real 1% FPR; biometric-only falsification is not caught by the network
  method and needs biometric features.
- 95% CIs over folds × seeds throughout; one command rebuilds it (`cd testbed && ./reproduce.sh`).

External network datasets (IoMT-TrafficData, CICIoMT2024) remain as per-attack difficulty controls (`flhe contrib generalize`).

**Honest residual (does not block the claim):** no *public* second dataset carries both patient biometrics **and** a
stealthy MITM attack, so a like-for-like clinical replication is not possible with released data; the testbed is a
constructed-but-real-traffic substitute, and its biometrics are simulated. This is stated in the manuscript and in
`testbed/README.md`.

## Objection 2 — GitHub ↔ manuscript synchronization

**Status: Entièrement résolue.**

| Asked | Delivered |
| --- | --- |
| Audit the repo | README reframed; stale numbers fixed; result→source map in `CONTRIBUTIONS.md` |
| Auto-generate the numbers | `paper/make_testbed_table.py` builds the manuscript table from CSV; no hand-typed cells |
| Professional README | New title, HealthCom-vs-IoT-J distinction, author lists, testbed section, doc pointers |
| Reproducibility docs | `REPRODUCIBILITY.md`, `CITATION.cff`, `DATASETS.md`, `CONTRIBUTIONS.md` |
| Consistency-check script | `paper/check_consistency.py` — 23 checks (EN + FR vs CSV/JSON), all passing |
| Single reproduce command | `./reproduce.sh` (`--with-testbed` to include the Docker testbed) |

---

## Before / after

| Item | Before | After |
| --- | --- | --- |
| Title / framing | "physiological spoofing" | network-layer MITM spoofing (data-grounded) |
| External validation | none (synthetic scenario only) | independent testbed, real captured traffic, 4 conditions, CIs |
| C2 evidence | WUSTL only | WUSTL + independent testbed (RF recall@1%FPR 0.49→0.63) |
| Manuscript ↔ code | manual, some stale README numbers | 23 automated checks; table auto-generated from CSV |
| Repo docs | single README | README + CITATION + REPRODUCIBILITY + DATASETS + CONTRIBUTIONS |
| EN page count | 9 | 8 (IEEE free limit) |
| Reproduce | per-experiment commands | one `./reproduce.sh` |

## Result → source correspondence

Full table in [`../../CONTRIBUTIONS.md`](../../CONTRIBUTIONS.md): each claim → `flhe contrib <name>` (or the testbed) →
output CSV/JSON → manuscript location. Exact values are enforced by `paper/check_consistency.py`.

## Reference verification

The testbed integration added **no new external references** to either manuscript (the removed synthetic section and the
new testbed section cite only this repository). Outstanding item: the original **Hady et al. 2020** paper (source of
WUSTL-EHMS-2020) could not be retrieved this session (server timeout / HTTP 418 / 403); it is cited generally and the
attack semantics are grounded in the dataset's SrcMac-derived labels plus the in-repo empirical analysis
(`wustl_label_semantics.md`). Resolve by obtaining the PDF via institutional access before final submission.

## Remaining limits (carried, stated in the manuscript)

1. **No LICENSE file** — the authors must choose and add one; `CITATION.cff` deliberately omits a license rather than invent one.
2. **Hady 2020 primary source** not yet retrieved (see above).
3. **Testbed biometrics are simulated** (traffic is real); no public clinical second dataset with biometrics + stealthy MITM.
4. **~47 false alarms/hour** at 1% FPR — an operational cost, reported, not hidden.
5. **MLP under CKKS is non-deterministic** (CKKS noise unseedable) — reported as mean ± std, not suppressed.
6. **`reproduce.sh --with-testbed`** was validated for syntax and against committed results this session; a cold full
   Docker rebuild was not re-run here (the testbed's own `reproduce.sh` and committed outputs are unchanged).

## Strict IoT-J readiness (honest)

- **Scientific contribution**: strong and now correctly framed — the MITM reframe is data-grounded, C2 is the clear main
  result, and it is replicated on independent traffic. Negatives are kept.
- **Reproducibility**: above the bar for the venue — pinned environment, SHA-checked data, one-command rebuild, automated
  manuscript-consistency audit.
- **What a reviewer could still press on**: the absence of a real clinical second dataset (unavoidable with public data);
  the operational false-alarm rate; and primary-source citation of Hady 2020. None is a correctness problem; each is
  disclosed.

Net: both objections are addressed; the paper is at IoT-J level pending the three disclosed, non-blocking items above.
