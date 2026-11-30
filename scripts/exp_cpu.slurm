#!/bin/bash -l
#SBATCH --clusters=wice
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=scripts/exp_%x_%A_%a.out

# One experiment = 3 seeds (42, 1, 2) running in parallel on CPU, 8 cores each.
# Usage, FROM the soil-spectra folder:
#   sbatch --job-name=<name> scripts/exp_cpu.slurm <name> <extra train.py options>
# Example:
#   sbatch --job-name=cnn_f10 scripts/exp_cpu.slurm cnn_f10 --model cnn --factor 10
# Output: runs/<name>_s42, runs/<name>_s1, runs/<name>_s2
module purge
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_NTASKS_PER_NODE

NAME=$1
shift
SEEDS=(42 1 2)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
echo "experiment: $NAME   seed: $SEED   options: $*   node: $(hostname)   start: $(date)"

python -m src.train --data real --variant snv --schedule plateau --epochs 200 --patience 25 \
  --seed "$SEED" --out "runs/${NAME}_s${SEED}" "$@"

echo "end: $(date)"
