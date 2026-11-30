#!/bin/bash
# Quick crash test of every new setting (3 epochs on 32 samples each, a few minutes in total).
# Run in the tunnel BEFORE submitting jobs:   bash scripts/smoke_test.sh
set -e
run() {
  echo "=== smoke test: $* ==="
  python -m src.train --data real --overfit 32 --epochs 3 --patience 1000 --out runs/overfit_smoke "$@" \
    | grep -E "Model:|input shape|epoch   2"
}
run --model cnn
run --model cnn --factor 10
run --model cnn --blocks 4
run --model cnn --augment basic
run --model lstm --chunk 10
run --model lstm --frontend conv
echo "=== all smoke tests passed ==="
