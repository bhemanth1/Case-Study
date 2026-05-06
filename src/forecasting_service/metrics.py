import numpy as np


def regression_metrics(y_true, y_pred) -> dict[str, float | None]:
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    err = actual - pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    non_zero = actual != 0
    mape = None
    if non_zero.any():
        mape = float(np.mean(np.abs(err[non_zero] / actual[non_zero])) * 100)
    return {"mae": mae, "rmse": rmse, "mape": mape}

