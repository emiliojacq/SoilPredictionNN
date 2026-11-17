#!/bin/bash
# Train the CNN once per seed, one after the other.
# Usage (from soil-spectra, modules loaded):
#   bash scripts/run_seeds.sh <variant> <schedule> <seed> [<seed> ...]
# Example: bash scripts/run_seeds.sh snv plateau 1 2
# Output per seed: runs/cnn_<variant>_<schedule>_s<seed>/
variant=$1
schedule=$2
shift 2
for seed in "$@"; do
  echo "=== variant $variant, schedule $schedule, seed $seed ==="
  python -m src.train --data real --variant "$variant" --schedule "$schedule" \
    --epochs 200 --patience 25 --seed "$seed" \
    --out "runs/cnn_${variant}_${schedule}_s${seed}"
done
echo "=== all seeds done ==="
