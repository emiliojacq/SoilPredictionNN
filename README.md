# SoilPredictionNN

Predicting eight topsoil properties from vis-NIR spectra (LUCAS 2009 Topsoil survey) with deep learning.
KU Leuven Deep Learning course project.

**Targets:** pH (CaCl2), pH (H2O), organic carbon (OC), CaCO3, N, P, K, CEC — predicted together by one multi-task model.
**Models:** 1D-CNN and bidirectional LSTM (PyTorch), compared with a PLSR baseline (scikit-learn).

## Data

LUCAS 2009 Topsoil: 19,035 samples from 23 EU countries, spectra 400–2499.5 nm (0.5 nm steps).
The data is **not included** in this repository (size and LUCAS usage terms). Expected files in `data/`:

| File | Content |
|---|---|
| `X_raw.parquet`, `X_snv.parquet`, `X_sg.parquet` | spectra (ID + bands); raw, SNV, Savitzky-Golay 1st derivative |
| `Y_scaled.parquet` | 8 targets; log(1+x) for OC, CaCO3, P, K, then standardised |
| `Y_scaler.csv` | mean, sd and log flag per target (to convert back to original units) |
| `metadata.parquet` | country, coordinates, land cover/use, quality notes |
| `split_ids.csv` | ID → train / validation / test (random 70/15/15) |

All scaling was fitted on the training rows only (verified with `src/check_data.py`).

## Method

- Input: bands averaged in groups of 20 → 210 features of 10 nm (cached in `data/cache/`).
- **CNN:** 3 blocks of Conv1d (kernel 7) + BatchNorm + ReLU + MaxPool (32/64/128 channels), global average pooling, head 128 → 64 → 8 (81k parameters).
- **LSTM:** 2-layer bidirectional LSTM (hidden 48), mean over time steps, head 96 → 64 → 8 (82k parameters).
- Training: multi-task masked MSE on the scaled targets, Adam (lr 1e-3, batch 64), learning rate halved when validation loss stalls, early stopping (patience 25), 3 seeds.
- **PLSR:** one model per target, number of components chosen on the validation set.
- Evaluation on the test set in **original units**: RMSE, MAE, R², RPIQ. Predictions clipped to the training range.

## Results (test R², random split, SNV input)

| Property | PLSR | CNN (3 seeds) | LSTM (3 seeds) |
|---|---|---|---|
| pH (CaCl2) | **0.897** | 0.889 ± 0.002 | 0.824 ± 0.008 |
| pH (H2O) | **0.887** | 0.880 ± 0.002 | 0.821 ± 0.007 |
| OC | 0.876 | **0.906 ± 0.004** | 0.879 ± 0.007 |
| CaCO3 | 0.613 | **0.720 ± 0.017** | 0.637 ± 0.147 |
| N | 0.837 | **0.910 ± 0.002** | 0.846 ± 0.013 |
| P | -1.208 | **0.185 ± 0.010** | -0.029 ± 0.009 |
| K | -0.481 | **0.435 ± 0.021** | 0.276 ± 0.004 |
| CEC | 0.674 | **0.763 ± 0.003** | 0.686 ± 0.013 |

## Repository structure

```
src/
  config.py          target names
  preprocess.py      band averaging
  data.py            loading, ID join, split, caching, inverse target scaling
  losses.py          masked multi-task MSE
  models/cnn1d.py    1D-CNN
  models/lstm.py     bidirectional LSTM
  train.py           training loop (early stopping, LR schedule, test evaluation)
  metrics.py         RMSE, MAE, R², RPIQ per target
  plsr.py            PLSR baseline
  postprocess.py     clipping to the training range
  compare.py         comparison table + scatter plots
  summarise.py       mean ± std over seeds
  inspect_data.py, check_data.py   data inspection and leakage checks
scripts/
  run_seeds.sh             train one model for several seeds
  train_lstm_cpu.slurm     Slurm job array (CPU) for the LSTM
  train_lstm.slurm         same on GPU (A100)
```

## How to run (VSC wICE)

```bash
module purge
module load PyTorch-bundle/2.9.1-foss-2025a-CUDA-12.8.0-whl
module load matplotlib/3.10.3-gfbf-2025a
cd $VSC_DATA/soil-spectra

# CNN, 3 seeds
bash scripts/run_seeds.sh snv plateau 42 1 2
# LSTM, 3 seeds as a Slurm job array
sbatch scripts/train_lstm_cpu.slurm
# PLSR baseline
python -m src.plsr --variant snv --out runs/plsr_snv
# summary (mean ± std over seeds)
python -m src.summarise --group PLSR=runs/plsr_snv --group "CNN=runs/cnn_snv_plateau_s*" --group "LSTM=runs/lstm_snv_plateau_s*" --out runs/summary
```
