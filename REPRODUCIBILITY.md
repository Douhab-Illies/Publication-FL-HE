# Reproducibility

Every number in the manuscript comes from a script in this repository; none is typed by hand. This file says how to
regenerate them, what is deterministic and what is not, and how we check that the two manuscripts stay consistent with
the code.

## Environment

- **Python** 3.11–3.14 (TenSEAL has no wheel beyond 3.14 yet). The committed results were produced with 3.14.7.
- **Exact versions** behind the committed results are pinned in [`requirements.lock`](requirements.lock).
- **Determinism flags.** All experiments run single-threaded to keep results bit-stable across machines:

  ```bash
  export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
  ```

- **Docker** (any recent engine; OrbStack works) is needed only for the independent network testbed, which captures
  real traffic on a loopback interface and therefore runs in a container with `NET_RAW`.

## Install

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## One command for everything

```bash
./reproduce.sh
```

This downloads the dataset (SHA-256 checked), runs the conference reproduction, the follow-up contributions (C1–C4),
the consistency audit, and the full test suite. The independent testbed is **opt-in** (it needs Docker and is slower):

```bash
./reproduce.sh --with-testbed      # also rebuilds the testbed from captured traffic
```

Or run each stage by hand:

```bash
flhe download                      # WUSTL-EHMS-2020, verified by SHA-256
flhe run                           # conference tables II–VI (~1 min)
flhe contrib                       # follow-up contributions C1–C4 -> results/contributions/
pytest                             # 35 tests
python paper/check_consistency.py  # manuscript numbers vs committed CSV/JSON
cd testbed && ./reproduce.sh       # independent testbed (Docker), 3 seeds
```

## What is deterministic, and what is not

| Component | Deterministic? | Why |
| --- | --- | --- |
| SVM, GNB, LR, RF (plaintext) | Yes, seed 42 | fixed seed, single-threaded |
| MLP under CKKS | **No** | CKKS noise cannot be seeded; reported as mean ± std over 30 runs |
| Forest under CKKS | Yes, with `round_counts: true` | decrypted counts are integers up to a tiny error; rounding gives the plaintext forest bit-for-bit |
| Testbed capture timing | **No** (statistically equivalent, not bit-identical) | real packets are scheduled by the OS; flow statistics and the conclusions reproduce across seeds, exact per-packet timestamps do not |

These non-determinisms are **kept and reported**, not hidden: the MLP spread is quantified (precision 0.74 ± 0.09,
ROC-AUC 0.933 ± 0.002 over 30 runs), and the testbed reports 95% confidence intervals over folds × seeds.

## Seeds

- Conference + contributions: NumPy `default_rng(42)`; all sub-seeds (mini-batches, bootstraps, candidate features)
  derive from it. Seed 42 is the only one that reproduces the published SVM, GNB and Dirichlet figures.
- Testbed: three independent generation seeds (42, 43, 44), sessions offset by ×100 per seed, times three model seeds.

## CKKS numerical-reproducibility claim (scope)

Rounding every update to a fixed-point grid before encryption makes the encrypted MLP bit-identical to the plaintext
one. This is a **numerical-reproducibility** result only. It is **not** a cryptographic (IND-CPA-D) security claim, and
the repository does not claim one.

## Consistency audit

[`paper/check_consistency.py`](paper/check_consistency.py) re-reads the committed CSV/JSON results and asserts that each
headline number in both manuscripts (EN and FR) matches the data — 23 checks, including the 7 testbed checks. Run it
before any manuscript edit; it must print all checks passing.

## Manuscripts

- English: [`paper/main.tex`](paper/main.tex) — compiles to 8 pages (IEEE free limit) with `tectonic --keep-logs main.tex`.
- French: [`paper/main-fr.tex`](paper/main-fr.tex) — mirror; compiles to 9 pages.

Both are updated only after the results they cite are regenerated and the consistency audit passes.
