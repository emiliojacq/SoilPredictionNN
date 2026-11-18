#!/bin/bash -l
#SBATCH --job-name=lstm_cpu
#SBATCH --clusters=wice
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=scripts/lstm_cpu_%A_%a.out

# Trains the LSTM on X_snv with the LR schedule on CPU (8 cores).
# Job array: 3 copies run in parallel, one per seed (42, 1, 2).
# Submit FROM the soil-spectra folder:   sbatch scripts/train_lstm_cpu.slurm
module purge
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=$SLURM_NTASKS_PER_NODE      # let PyTorch use all 8 cores

SEEDS=(42 1 2)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
echo "node: $(hostname)   seed: $SEED   threads: $OMP_NUM_THREADS   start: $(date)"

MODEL=lstm bash scripts/run_seeds.sh snv plateau "$SEED"

echo "end: $(date)"
