"""Guards for temperature scaling: identity at T=1, recovers a known temperature, no self-fitting.

Run from the repo root with:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.calibration import apply_temperature, cross_fit, fit_temperature  # noqa: E402
from eventflow.metrics import log_loss  # noqa: E402


def _calibrated_sample(n=6000, k=14, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 1.5, (n, k))
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = (P.cumsum(1) < rng.random((n, 1))).sum(1)          # labels drawn from P: P is calibrated
    return P, np.minimum(y, k - 1)


def test_temperature_one_is_identity_and_rows_sum_to_one():
    P, _ = _calibrated_sample(200)
    assert np.allclose(apply_temperature(P, 1.0), P)
    assert np.allclose(apply_temperature(P, 2.5).sum(1), 1.0)


def test_recovers_overconfidence():
    P, y = _calibrated_sample()
    sharp = apply_temperature(P, 0.5)                       # an over-confident version of a calibrated model
    T = fit_temperature(sharp, y)
    assert 1.8 < T < 2.2                                    # undoing it needs T near 2
    assert log_loss(apply_temperature(sharp, T), y) < log_loss(sharp, y)
    assert abs(fit_temperature(P, y) - 1.0) < 0.1           # a calibrated model is left alone


def test_cross_fit_never_uses_the_held_out_fold():
    P, y = _calibrated_sample(3000)
    fold = np.repeat(np.arange(3), 1000)
    y_poisoned = y.copy()
    y_poisoned[fold == 0] = 0                               # change only fold 0's labels
    _, t_clean = cross_fit(P, y, fold)
    _, t_poisoned = cross_fit(P, y_poisoned, fold)
    assert np.isclose(t_clean[0], t_poisoned[0])            # fold 0's T comes from folds 1 and 2 only
    assert not np.isclose(t_clean[1], t_poisoned[1])
