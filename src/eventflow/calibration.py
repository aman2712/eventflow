"""Temperature scaling of out-of-fold probabilities (DECISIONS.md D6 and D11).

A model's probabilities P are rescaled as softmax(log P / T). T > 1 softens over-confident
predictions, T < 1 sharpens under-confident ones; T = 1 changes nothing. Ranking is unchanged,
so accuracy is unchanged; only Log Loss moves.

Fitting T on the same rows it is scored on would flatter the result, so `cross_fit` learns T for
each fold from the other folds' out-of-fold predictions and applies it to the held-out fold. For
the final test predictions, T is fitted once on all out-of-fold predictions (`fit_temperature`).
"""
import numpy as np
from scipy.optimize import minimize_scalar

from .metrics import EPS, log_loss, paired_difference

T_BOUNDS = (0.25, 4.0)


def apply_temperature(P, T):
    """softmax(log P / T), computed stably. Rows of the result sum to 1."""
    logp = np.log(np.clip(np.asarray(P, float), EPS, 1.0)) / float(T)
    logp -= logp.max(1, keepdims=True)
    Q = np.exp(logp)
    return Q / Q.sum(1, keepdims=True)


def fit_temperature(P, y, bounds=T_BOUNDS):
    """The T in `bounds` that minimises Log Loss of apply_temperature(P, T) on (P, y)."""
    res = minimize_scalar(lambda logT: log_loss(apply_temperature(P, np.exp(logT)), y),
                          bounds=np.log(bounds), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(res.x))


def cross_fit(P, y, fold):
    """Calibrate each fold with a T fitted on the other folds. Returns (calibrated P, T per fold)."""
    P, y, fold = np.asarray(P, float), np.asarray(y, int), np.asarray(fold)
    out = np.empty_like(P)
    temps = {}
    for f in np.unique(fold):
        held = fold == f
        temps[int(f)] = fit_temperature(P[~held], y[~held])
        out[held] = apply_temperature(P[held], temps[int(f)])
    return out, temps


def calibration_report(P, y, fold):
    """Cross-fitted temperature scaling plus the numbers worth logging."""
    Q, temps = cross_fit(P, y, fold)
    diff, se = paired_difference(Q, P, y)
    return {"P_calibrated": Q, "temps": temps, "T_all": fit_temperature(P, y),
            "logloss_raw": log_loss(P, y), "logloss_calibrated": log_loss(Q, y),
            "paired_diff": diff, "paired_se": se}
