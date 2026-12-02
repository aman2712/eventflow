"""Guards for cross-validation: clean splits, correct targets, valid probabilities."""
import numpy as np

from eventflow.cv import CVSettings, cross_validate, make_cv_folds
from eventflow.data import SEQ_ID
from eventflow.metrics import log_loss
from eventflow.models import MODELS
from eventflow.splits import BURN_IN

from conftest import K, small

SMALL = small(150)
SEQ = SMALL[SEQ_ID].to_numpy()


def uniform(fold):
    return np.full((len(fold.val_rows), K), 1 / K)


def test_folds_are_clean_splits_with_correct_targets():
    folds = make_cv_folds(SMALL)
    result = cross_validate(uniform, folds)
    assert len(folds) == 5 and abs(result.logloss - np.log(K)) < 1e-9
    for f in folds:
        assert not set(SEQ[f.fit_rows]) & set(SEQ[f.val_rows])            # no sequence on both sides
        assert (SEQ[f.fit_rows] == SEQ[f.fit_rows + 1]).all()             # every fit row has a next event
        assert (f.pos[f.fit_rows] + 1 >= BURN_IN).all()                   # burn-in targets are left out
        assert (f.y_val == f.ev[f.val_rows + 1]).all()                    # the answer is the next event


def test_in_train_marks_exactly_the_training_sequences():
    for f in make_cv_folds(SMALL):
        assert f.in_train[f.fit_rows].all() and not f.in_train[f.val_rows].any()
        assert set(SEQ[f.in_train]).isdisjoint(SEQ[~f.in_train])


def test_burn_in_can_be_switched_off():
    assert any((f.pos[f.fit_rows] == 0).any() for f in make_cv_folds(SMALL, CVSettings(burn_in=None)))


def test_max_fit_rows_caps_training_rows():
    assert all(len(f.fit_rows) == 500 for f in make_cv_folds(SMALL, CVSettings(max_fit_rows=500)))


def test_a_fresh_fold_seed_draws_other_folds_and_rows():
    a, b = make_cv_folds(SMALL), make_cv_folds(SMALL, CVSettings(fold_seed=2026))
    assert not np.array_equal(np.concatenate([f.val_rows for f in a]), np.concatenate([f.val_rows for f in b]))


def test_cleaner_settings_reach_the_cleaning():
    kept = make_cv_folds(SMALL, CVSettings(cleaner=(("drop_noise", False),)))[0]
    assert "telemetry_ch_1" in kept.clean.columns
    assert "telemetry_ch_1" not in make_cv_folds(SMALL)[0].clean.columns


def test_the_prior_beats_uniform_and_returns_full_distributions():
    result = cross_validate(lambda fold: MODELS["ngram"](fold, order=0), make_cv_folds(SMALL))
    assert result.logloss < np.log(K) and np.allclose(result.P.sum(1), 1)
    assert log_loss(result.P, result.y) == result.logloss


def test_logistic_regression_beats_uniform():
    folds = make_cv_folds(SMALL)
    result = cross_validate(lambda f: MODELS["logreg"](f, groups=["current", "counts", "recency"], C=0.1, max_iter=200), folds)
    assert result.P.shape == (len(result.y), K) and np.allclose(result.P.sum(1), 1)
    assert result.logloss < np.log(K) - 0.3
