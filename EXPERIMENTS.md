# Experiment log

One entry per experiment. Rules we follow:
- **One change at a time**, compared with the previous best setup.
- **Decide on the validation set** (best validation loss, mean over 3 seeds). The test set is only reported.
- Run folders are named `<model>_<variant>_<setting>_s<seed>`; `python -m src.collect_runs` lists all of them.

Template:

```
## E<n>: <short title> (<date>)
Change:    what is different from the previous best
Why:       the reason / hypothesis
Runs:      runs/<name>_s*  (seeds 42, 1, 2)
Val loss:  mean ± std            (previous best: ...)
Test R2:   main properties (OC, pH H2O, N, ...)
Decision:  keep / reject, and why
```

---

## E0: Data checks (16 Nov 2026)
- 19,035 samples, IDs aligned across all files, random split 13,324 / 2,855 / 2,856.
- Target and spectra scaling fitted on training rows only (checked numerically): no leakage.
- log(1+x) for OC, CaCO3, P, K confirmed by partner; SG = 1st derivative (window 11, order 2).

## E1: First CNN (16 Nov 2026)
Change:    baseline 1D-CNN (3 conv blocks, 81k parameters), Adam lr 1e-3, early stopping patience 15
Runs:      runs/cnn_snv_s42 (1 seed)
Val loss:  0.2951
Test R2:   OC 0.907, pH H2O 0.835, N 0.893, CEC 0.738, CaCO3 0.729
Note:      validation loss very noisy; pH predictions compressed at the extremes

## E2: PLSR baseline (16-17 Nov 2026)
Change:    PLSR per property, components 1-210 chosen on validation (fast exact one-fit search)
Runs:      runs/plsr_snv (also plsr_raw, plsr_sg)
Test R2:   SNV: pH H2O 0.887, OC 0.876, N 0.837, CEC 0.674; raw/SG better for OC, N, CEC
Note:      109-165 components needed; predictions clipped to the training range (also for all DL models)

## E3: Learning-rate schedule for the CNN (17 Nov 2026)
Change:    halve lr when validation loss stalls 5 epochs; patience 15 -> 25
Why:       noisy validation loss, early stop at epoch 22 while training loss still falling
Runs:      runs/cnn_snv_plateau_s42, _s1, _s2
Val loss:  ~0.25 (previous best 0.2951)
Test R2:   pH H2O 0.880 ± 0.002, OC 0.906 ± 0.004, N 0.910 ± 0.002, CEC 0.763 ± 0.003
Decision:  keep (clear improvement, very stable over seeds)

## E4: LSTM, same setup as E3 (18 Nov 2026)
Change:    2-layer bidirectional LSTM (hidden 48, 82k parameters), gradient clipping 1.0, same training as E3
Runs:      runs/lstm_snv_plateau_s42, _s1, _s2 (CPU Slurm array; GPU queue was ~15 h)
Test R2:   pH H2O 0.821 ± 0.007, OC 0.879 ± 0.007, N 0.846 ± 0.013, CaCO3 0.637 ± 0.147
Decision:  clearly below the CNN; roughly PLSR level -> needs improvement (next experiments)

## Next
- E5+: LSTM improvements (e.g. chunked input, conv front-end), CNN optimisation (depth/width, ensemble)
- Comparison with published LUCAS results

## E6-E10: Round 1 (30 Nov 2026), 3 seeds each, compared with E3 (CNN) / E4 (LSTM)
E6  cnn_f10    420 inputs (factor 10)      val 0.2738 (ens 0.2666) -> worse, drop
E7  cnn_b4     4 conv blocks (320k par.)   val 0.2434 (ens 0.2313) -> better, KEEP; starts to overfit
E8  cnn_aug    augmentation                val 0.2678 (ens 0.2618) -> worse on random split, drop for now
E9  lstm_ch10  10 values per step          val 0.3134 (ens 0.2972) -> better, but E10 better
E10 lstm_conv  conv front-end (98k par.)   val 0.2891 (ens 0.2706) -> much better, KEEP
## E11-E14: Round 2 (30 Nov 2026), 3 seeds each, vs cnn_b4 (E7) / lstm_conv (E10)
E11 cnn_b4_aug     + augmentation            val 0.2521 (ens 0.2455) -> worse, drop
E12 cnn_b4_wd      + weight decay 0.01       val 0.2429 (ens 0.2320) -> no difference (within noise), drop
E13 lstm_conv_h96  hidden 96 (339k params)   val 0.2935 (ens 0.2707) -> no gain, drop
E14 lstm_conv_aug  + augmentation            val 0.2913 (ens 0.2745) -> slightly worse, drop
Conclusion: regularisation not needed (early stopping suffices); LSTM is worse than CNN even at equal size.

## FINAL MODELS (chosen on validation, frozen)
CNN:  cnn_b4    (4 conv blocks, 320k params), 3-seed ensemble, val 0.2313
LSTM: lstm_conv (conv front-end + BiLSTM, 98k params), 3-seed ensemble, val 0.2706