"""Cross-validation shared by every model.

A model is a function `fit_predict(fold) -> P` that trains on the fold's training rows and returns
an (n_val, n_classes) probability matrix for its validation rows. This module owns everything that
must be identical across models: the sequence-level folds, the cleaning fitted on each fold's
training sequences, the burn-in rule, the validation prefixes and the scoring.
"""
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .cleaning import Cleaner
from .data import EVENT, IDX, SEQ_ID
from .features.history import event_vocabulary
from .metrics import log_loss, log_loss_se
from .splits import BURN_IN, SEED, make_folds, prediction_rows


@dataclass(frozen=True)
class CVSettings:
    """How validation is run. The defaults are the project's procedure; each field exists so that a
    controlled experiment can change it.

    scheme        which validation prefixes are scored (splits.SCHEMES)
    burn_in       targets before this position are not trained on; None trains on every target
    max_fit_rows  random cap on training rows per fold, for speed
    fold_seed     draws the folds and the random cutoffs; another value gives a fresh split
    cleaner       arguments of cleaning.Cleaner, as sorted (name, value) pairs
    """
    scheme: str = "test_like_plus"
    burn_in: int | None = BURN_IN
    max_fit_rows: int | None = None
    n_splits: int = 5
    fold_seed: int = SEED
    cleaner: tuple = ()


@dataclass(eq=False)
class Fold:
    """Everything a model may use. Row numbers index `clean`, `ev`, `pos` and `next_ev`.

    A fit row r trains on the event at r + 1; a validation row r is the last observed event of a
    prefix whose answer is the event at r + 1. `cache` keeps inputs built from this fold, so models
    run on the same fold object can share them.
    """
    index: int
    clean: pd.DataFrame     # the whole table, cleaned by a Cleaner fitted on this fold's training sequences
    classes: list
    ev: np.ndarray          # event code of every row
    pos: np.ndarray         # position of every row inside its sequence
    next_ev: np.ndarray     # event code of the next row in the same sequence, -1 on a sequence's last row
    in_train: np.ndarray    # True for every row of this fold's training sequences
    fit_rows: np.ndarray
    val_rows: np.ndarray
    cache: dict = field(default_factory=dict, repr=False)

    @property
    def y_fit(self):
        return self.next_ev[self.fit_rows]

    @property
    def y_val(self):
        return self.next_ev[self.val_rows]


@dataclass
class CVResult:
    P: np.ndarray           # out-of-fold probabilities, one row per validation prefix
    y: np.ndarray
    rows: np.ndarray
    fold: np.ndarray        # fold index of every row of P

    @property
    def logloss(self):
        return log_loss(self.P, self.y)

    @property
    def se(self):
        return log_loss_se(self.P, self.y)

    @property
    def fold_scores(self):
        return np.array([log_loss(self.P[self.fold == f], self.y[self.fold == f]) for f in np.unique(self.fold)])

    @property
    def fold_sd(self):
        return float(self.fold_scores.std(ddof=1))


def make_cv_folds(train, settings=CVSettings()):
    """One Fold per held-out group of sequences."""
    classes = event_vocabulary(train)
    ev = train[EVENT].map({c: i for i, c in enumerate(classes)}).to_numpy()
    seq, pos = train[SEQ_ID].to_numpy(), train[IDX].to_numpy()
    next_ev = np.r_[ev[1:], -1]
    next_ev[np.r_[seq[1:] != seq[:-1], True]] = -1
    assignment = make_folds(train, settings.n_splits, settings.fold_seed)
    folds = []
    for f in range(settings.n_splits):
        val_ids = set(assignment.loc[assignment.fold == f, SEQ_ID])
        is_val = np.isin(seq, list(val_ids))
        clean = Cleaner(**dict(settings.cleaner)).fit(train[~is_val]).transform(train)
        assert (clean[SEQ_ID].to_numpy() == seq).all(), "cleaning changed the row order"
        fit_rows = np.flatnonzero(~is_val & (next_ev >= 0) & (pos + 1 >= (settings.burn_in or 0)))
        if settings.max_fit_rows and len(fit_rows) > settings.max_fit_rows:
            rng = np.random.default_rng(settings.fold_seed + f)
            fit_rows = np.sort(rng.choice(fit_rows, settings.max_fit_rows, replace=False))
        val_rows = prediction_rows(train, val_ids, settings.scheme, seed=settings.fold_seed + f)
        folds.append(Fold(f, clean, classes, ev, pos, next_ev, ~is_val, fit_rows, val_rows))
    return folds


def make_final_fold(train, test, settings=CVSettings()):
    """One Fold that trains on every training sequence and predicts the next event of each test prefix.

    The table is the training sequences followed by the test prefixes, cleaned by a Cleaner fitted
    on the training sequences only. Its validation rows are the last event of each test prefix, in
    the order of the prefixes' sequence ids; their answers are unknown, so y_val is -1.
    """
    if set(train[SEQ_ID]) & set(test[SEQ_ID]):
        raise ValueError("training and test sequence ids overlap")
    classes = event_vocabulary(train)
    table = Cleaner(**dict(settings.cleaner)).fit(train).transform(pd.concat([train, test], ignore_index=True))
    seq, pos = table[SEQ_ID].to_numpy(), table[IDX].to_numpy()
    ev = table[EVENT].map({c: i for i, c in enumerate(classes)}).to_numpy()
    last = np.r_[seq[1:] != seq[:-1], True]
    next_ev = np.where(last, -1, np.r_[ev[1:], -1])
    in_train = np.isin(seq, train[SEQ_ID].unique())
    fit_rows = np.flatnonzero(in_train & (next_ev >= 0) & (pos + 1 >= (settings.burn_in or 0)))
    if settings.max_fit_rows and len(fit_rows) > settings.max_fit_rows:
        rng = np.random.default_rng(settings.fold_seed)
        fit_rows = np.sort(rng.choice(fit_rows, settings.max_fit_rows, replace=False))
    val_rows = np.flatnonzero(~in_train & last)
    final = settings.n_splits          # an index no validation fold has, so its random draws are its own
    return Fold(final, table, classes, ev, pos, next_ev, in_train, fit_rows, val_rows)


def fold_predictions(fit_predict, folds):
    """Yield (fold, P) for each fold: the model trained on the fold, scored on its validation rows."""
    for fold in folds:
        t0 = time.time()
        P = fit_predict(fold)
        _check_probabilities(P, fold)
        print(f"fold {fold.index}: log loss {log_loss(P, fold.y_val):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        yield fold, P


def cross_validate(fit_predict, folds):
    """Score `fit_predict` on every fold and pool the out-of-fold predictions."""
    P, y, rows, fold_of = [], [], [], []
    for fold, p in fold_predictions(fit_predict, folds):
        P.append(p)
        y.append(fold.y_val)
        rows.append(fold.val_rows)
        fold_of.append(np.full(len(p), fold.index))
    return CVResult(np.vstack(P), np.concatenate(y), np.concatenate(rows), np.concatenate(fold_of))


def _check_probabilities(P, fold):
    expected = (len(fold.val_rows), len(fold.classes))
    if P.shape != expected:
        raise ValueError(f"fold {fold.index}: expected {expected} probabilities, got {P.shape}")
    if not np.isfinite(P).all() or not np.allclose(P.sum(1), 1.0, atol=1e-6):
        raise ValueError(f"fold {fold.index}: probabilities must be finite and sum to 1 per row")
