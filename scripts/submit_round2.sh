#!/bin/bash
# Round 2: build on the round-1 winners (cnn_b4, lstm_conv). 4 experiments x 3 seeds = 12 CPU jobs.
# Run FROM the soil-spectra folder:   bash scripts/submit_round2.sh
sbatch --job-name=cnn_b4_aug    scripts/exp_cpu.slurm cnn_b4_aug    --model cnn --blocks 4 --augment basic        # E11
sbatch --job-name=cnn_b4_wd     scripts/exp_cpu.slurm cnn_b4_wd     --model cnn --blocks 4 --wd 0.01              # E12
sbatch --job-name=lstm_conv_h96 scripts/exp_cpu.slurm lstm_conv_h96 --model lstm --frontend conv --hidden 96      # E13
sbatch --job-name=lstm_conv_aug scripts/exp_cpu.slurm lstm_conv_aug --model lstm --frontend conv --augment basic  # E14
