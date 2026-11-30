#!/bin/bash
# Round 1 of improvements: 5 experiments x 3 seeds = 15 CPU jobs.
# Run FROM the soil-spectra folder:   bash scripts/submit_round1.sh
# Each change is compared with its own baseline (same seeds):
#   CNN experiments  vs runs/cnn_snv_plateau_s*   (E3)
#   LSTM experiments vs runs/lstm_snv_plateau_s*  (E4)
sbatch --job-name=cnn_f10   scripts/exp_cpu.slurm cnn_f10   --model cnn --factor 10        # E6: 420 inputs instead of 210
sbatch --job-name=cnn_b4    scripts/exp_cpu.slurm cnn_b4    --model cnn --blocks 4         # E7: 4th conv block
sbatch --job-name=cnn_aug   scripts/exp_cpu.slurm cnn_aug   --model cnn --augment basic    # E8: spectral augmentation
sbatch --job-name=lstm_ch10 scripts/exp_cpu.slurm lstm_ch10 --model lstm --chunk 10        # E9: 10 values per step
sbatch --job-name=lstm_conv scripts/exp_cpu.slurm lstm_conv --model lstm --frontend conv   # E10: conv front-end
