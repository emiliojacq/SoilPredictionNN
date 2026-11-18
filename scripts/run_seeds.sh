#!/bin/bash
# Train a model once per seed, one after the other.
# Usage (from soil-spectra, modules loaded):
#   bash scripts/run_seeds.sh <variant> <schedule> <seed> [<seed> ...]
# The model is CNN by default; for the LSTM put MODEL=lstm in front:
#   MODEL=lstm bash scripts/run_seeds.sh snv plateau 42 1 2
# Output per seed: runs/<model>_<variant>_<schedule>_s<seed>/
model=${MODEL:-cnn}
variant=$1
schedule=$2
shift 2
for seed in "$@"; do
  echo "=== model $model, variant $variant, schedule $schedule, seed $seed ==="
  python -m src.train --model "$model" --data real --variant "$variant" --schedule "$schedule" \
    --epochs 200 --patience 25 --seed "$seed" \
    --out "runs/${model}_${variant}_${schedule}_s${seed}"
done
echo "=== all seeds done ==="
