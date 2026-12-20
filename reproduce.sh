#!/usr/bin/env bash
# One-command reproduction of every result in the repository.
#
#   ./reproduce.sh                 conference tables + contributions C1-C4 + tests + consistency audit
#   ./reproduce.sh --with-testbed  also rebuild the independent network testbed (needs Docker, slower)
#
# Expects the project venv at ./.venv (see REPRODUCIBILITY.md for setup).
set -euo pipefail
cd "$(dirname "$0")"

export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1

if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
  FLHE=".venv/bin/flhe"
else
  echo "!! no ./.venv found — see REPRODUCIBILITY.md (python -m venv .venv && pip install -e '.[dev]')" >&2
  exit 1
fi

WITH_TESTBED=0
for arg in "$@"; do
  case "$arg" in
    --with-testbed) WITH_TESTBED=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

echo ">> [1/5] download WUSTL-EHMS-2020 (SHA-256 checked)"
"$FLHE" download

echo ">> [2/5] conference reproduction (tables II-VI)"
"$FLHE" run

echo ">> [3/5] follow-up contributions C1-C4"
"$FLHE" contrib

echo ">> [4/5] test suite (35 tests)"
"$PY" -m pytest

echo ">> [5/5] manuscript consistency audit (23 checks)"
"$PY" -I paper/check_consistency.py

if [ "$WITH_TESTBED" -eq 1 ]; then
  echo ">> [extra] independent network testbed (Docker)"
  ( cd testbed && ./reproduce.sh )
else
  echo ">> testbed skipped (pass --with-testbed to rebuild it; committed results are in testbed/results/)"
fi

echo ">> done."
