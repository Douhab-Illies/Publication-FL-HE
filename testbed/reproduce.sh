#!/usr/bin/env bash
# One-command reproduction of the independent IoMT testbed (reviewer objection #1).
# Generates REAL captured network traffic with controlled MITM attacks for three seeds, extracts the
# flow dataset, runs the leakage-free experiments, and regenerates the results report.
#
# Requires: Docker (for the capture container) and the project venv at ../.venv with pandas + scikit-learn.
# Usage:  cd testbed && ./reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"

PY="../.venv/bin/python"
export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1

echo ">> building capture image"
docker build -q -t flhe-testbed . >/dev/null

for S in 42 43 44; do
  DIR=$([ "$S" = 42 ] && echo data || echo "data_s$S")
  echo ">> seed $S: capture (10 sessions x 60s) -> $DIR"
  mkdir -p "$DIR"
  docker run --rm --cap-add=NET_RAW -v "$PWD/$DIR:/data" flhe-testbed \
    --sessions 10 --duration 60 --seed "$S" --out /data
  echo ">> seed $S: extract flow features"
  $PY -I extract_features.py --data "$DIR" --window 8 --out "$DIR/testbed_flows.csv"
done

echo ">> experiments (EXP2) + report"
$PY -I -W ignore run_experiments.py --seeds 42 43 44 --data data --out results
$PY -I generate_report.py
echo ">> done. See testbed/results/RESULTS.md and testbed/results/exp2_testbed.csv"
