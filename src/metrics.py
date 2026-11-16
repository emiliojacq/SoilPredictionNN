import numpy as np, pandas as pd
from src.config import TARGETS

def evaluate(y_true, y_pred):
    # compare predictions with true values, ignoring missing (NaN) entries
    m = ~np.isnan(y_true)
    t, p = y_true[m], y_pred[m]
    rmse = np.sqrt(np.mean((t - p) ** 2))
    mae = np.mean(np.abs(t - p))
    r2 = 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    rpiq = (np.percentile(t, 75) - np.percentile(t, 25)) / rmse
    return dict(RMSE=rmse, MAE=mae, R2=r2, RPIQ=rpiq, n=int(m.sum()))

def results_table(Y_true, Y_pred):
    # one row per target
    return pd.DataFrame(
        [evaluate(Y_true[:, j], Y_pred[:, j]) for j in range(len(TARGETS))],
        index=TARGETS,
    )