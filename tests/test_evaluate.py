"""Guards for the cross-validation runner: clean splits, correct targets, valid probabilities.

Run from the repo root with:  python -m pytest tests -q
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.data import EVENT, SEQ_ID, load_train  # noqa: E402
from eventflow.evaluate import CVSettings, cross_validate  # noqa: E402
from eventflow.metrics import log_loss  # noqa: E402
from eventflow.models import REGISTRY  # noqa: E402
from eventflow.splits import BURN_IN  # noqa: E402

_train = load_train()
SMALL = _train[_train[SEQ_ID].isin(_train[SEQ_ID].drop_duplicates().iloc[:150])].reset_index(drop=True)
K = SMALL[EVENT].nunique()


def _uniform_runner(folds):
    def fit_predict(fold):
        folds.append(fold)
        return np.full((len(fold.val_rows), K), 1 / K)
    return fit_predict


def test_folds_are_clean_splits_with_correct_targets():
    folds = []
    res = cross_validate(_uniform_runner(folds), train=SMALL)
    seq = SMALL[SEQ_ID].to_numpy()
    assert len(folds) == 5 and abs(res.logloss - np.log(K)) < 1e-9
    for f in folds:
        assert not set(seq[f.fit_rows]) & set(seq[f.val_rows])               # no sequence in both
        assert (seq[f.fit_rows] == seq[f.fit_rows + 1]).all()                # fit targets exist
        assert (f.pos[f.fit_rows] + 1 >= BURN_IN).all()                      # burn-in targets excluded
        assert (f.y_val == f.ev[f.val_rows + 1]).all()                       # answers are the next event


def test_burn_in_can_be_switched_off():
    folds = []
    cross_validate(_uniform_runner(folds), CVSettings(burn_in=None), train=SMALL)
    assert any((f.pos[f.fit_rows] == 0).any() for f in folds)


def test_max_fit_rows_caps_training_rows():
    folds = []
    cross_validate(_uniform_runner(folds), CVSettings(max_fit_rows=500), train=SMALL)
    assert all(len(f.fit_rows) == 500 for f in folds)


def test_ngram_prior_beats_uniform_and_returns_full_distributions():
    res = cross_validate(lambda fold: REGISTRY["ngram"](fold, order=0), train=SMALL)
    assert res.logloss < np.log(K) and np.allclose(res.P.sum(1), 1)
    assert log_loss(res.P, res.y) == res.logloss


def test_in_train_marks_exactly_the_training_sequences():
    folds = []
    cross_validate(_uniform_runner(folds), train=SMALL)
    seq = SMALL[SEQ_ID].to_numpy()
    for f in folds:
        assert f.in_train[f.fit_rows].all() and not f.in_train[f.val_rows].any()
        assert set(seq[f.in_train]).isdisjoint(seq[~f.in_train])


def test_fitted_features_use_no_validation_sequences_or_future():
    """Scrambling validation events after each sequence's last prediction point changes nothing."""
    from eventflow.fitted_features import FITTED
    folds = []
    cross_validate(_uniform_runner(folds), train=SMALL)
    fold = folds[0]
    seq = SMALL[SEQ_ID].to_numpy()
    last_scored = pd.Series(fold.pos[fold.val_rows]).groupby(seq[fold.val_rows]).max()
    unseen = ~fold.in_train & (fold.pos > pd.Series(seq).map(last_scored).to_numpy())
    scrambled = dataclasses.replace(fold, ev=np.where(unseen, (fold.ev + 1) % K, fold.ev))
    rows = np.r_[fold.fit_rows, fold.val_rows]
    for name, build in FITTED.items():
        before, after = build(fold, rows).to_numpy(), build(scrambled, rows).to_numpy()
        assert np.isfinite(before).all() and np.allclose(before[:, -K:].sum(1), 1), name
        assert unseen.any() and np.allclose(before, after), name


def test_overrides_reach_nested_keys_without_touching_the_base():
    from eventflow.train import apply_overrides
    base = {"params": {"groups": ["a", "b"]}, "burn_in": 30}
    cfg = apply_overrides(base, ["params.without=[b]", "burn_in=null", "cleaner.spike_z=.inf"])
    assert cfg == {"params": {"groups": ["a", "b"], "without": ["b"]}, "burn_in": None,
                   "cleaner": {"spike_z": float("inf")}}
    assert base == {"params": {"groups": ["a", "b"]}, "burn_in": 30}


def test_logistic_regression_beats_uniform_and_returns_full_distributions():
    groups = ["current", "counts", "recency"]
    res = cross_validate(lambda fold: REGISTRY["logreg"](fold, groups=groups, C=0.1, max_iter=200), train=SMALL)
    assert res.P.shape == (len(res.y), K) and np.allclose(res.P.sum(1), 1)
    assert res.logloss < np.log(K) - 0.3
