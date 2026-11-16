#!/bin/bash
#SBATCH --job-name=soil_dummy
#SBATCH --account=lp_deeplearning_gt_2026b
#SBATCH --clusters=wice
#SBATCH --partition=gpu_a100_debug
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=scripts/soil_%j.out
#SBATCH --error=scripts/soil_%j.err

module purge
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl

python -m src.train --epochs 30 --out runs/dummy_gpu || exit 1