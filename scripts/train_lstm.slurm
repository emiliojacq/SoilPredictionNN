#!/bin/bash -l
#SBATCH --job-name=lstm_snv
#SBATCH --clusters=wice
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=1
#SBATCH --time=02:00:00
#SBATCH --output=scripts/lstm_%j.out

# Trains the LSTM on X_snv with the LR schedule, 3 seeds, one after the other, on 1 A100 GPU.
# Submit FROM the soil-spectra folder:   sbatch scripts/train_lstm.slurm
module purge
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
cd "$SLURM_SUBMIT_DIR"

echo "node: $(hostname)   start: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"

MODEL=lstm bash scripts/run_seeds.sh snv plateau 42 1 2

echo "end: $(date)"
