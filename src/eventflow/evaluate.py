"""Cross-validation runner shared by every model.

A model is a function ``fit_predict(fold) -> P`` that trains on the fold's training rows and
returns an (n_val, n_classes) probability matrix for its validation rows. The runner owns
everything that must be identical across models: the sequence-level folds, the train-fitted
cleaning, the burn-in rule, the validation prefixes and the scoring.
"""
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .cleaning import Cleaner
from .data import EVENT, IDX, SEQ_ID, load_train
from .features import event_vocabulary
from .metrics import log_loss, log_loss_se
from .splits import BURN_IN, SEED, make_folds, prediction_rows


@dataclass(frozen=True)
class CVSettings:
    """How validation is run. The defaults are the project's procedure (DECISIONS.md, D1 and D2);
    each field exists so that one controlled experiment can change it.

    burn_in:      targets before this position are not trained on (None keeps them)
    max_fit_rows: random cap on training rows per fold, for speed
    make_cleaner: builds the Cleaner that is fitted on each fold's training sequences
    """
    scheme: str = "test_like_plus"
    burn_in: int | None = BURN_IN
    max_fit_rows: int | None = None
    n_splits: int = 5
    seed: int = SEED
    make_cleaner: Callable[[], Cleaner] = Cleaner


@dataclass
class Fold:
    """Everything a model may use. Row numbers index `clean`, `ev` and `pos`.

    A fit row r trains on the event at r + 1; a validation row r is the last observed event
    of a prefix whose next event (the answer) is at r + 1.
    """
    index: int
    clean: pd.DataFrame     # whole table, cleaned with a Cleaner fitted on this fold's training sequences only
    classes: list
    ev: np.ndarray          # event code of every row
    pos: np.ndarray         # position of every row inside its sequence
    in_train: np.ndarray    # True for every row of this fold's training sequences
    fit_rows: np.ndarray
    val_rows: np.ndarray
    y_fit: np.ndarray
    y_val: np.ndarray


@dataclass
class CVResult:
    P: np.ndarray           # out-of-fold probabilities, one row per validation prefix
    y: np.ndarray
    rows: np.ndarray
    fold: np.ndarray        # fold index of every row of P
    classes: list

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


def iter_folds(train, settings=CVSettings()):
    """Yield one Fold per held-out group of sequences."""
    classes = event_vocabulary(train)
    ev = train[EVENT].map({c: i for i, c in enumerate(classes)}).to_numpy()
    seq, pos = train[SEQ_ID].to_numpy(), train[IDX].to_numpy()
    nxt = np.r_[ev[1:], -1]
    nxt[np.r_[seq[1:] != seq[:-1], True]] = -1
    folds = make_folds(train, settings.n_splits, settings.seed)
    for f in range(settings.n_splits):
        val_ids = set(folds.loc[folds.fold == f, SEQ_ID])
        is_val = np.isin(seq, list(val_ids))
        clean = settings.make_cleaner().fit(train[~is_val]).transform(train)
        assert (clean[SEQ_ID].to_numpy() == seq).all(), "cleaning changed the row order"
        fit_rows = np.flatnonzero(~is_val & (nxt >= 0) & (pos + 1 >= (settings.burn_in or 0)))
        if settings.max_fit_rows and len(fit_rows) > settings.max_fit_rows:
            rng = np.random.default_rng(settings.seed + f)
            fit_rows = np.sort(rng.choice(fit_rows, settings.max_fit_rows, replace=False))
        val_rows = prediction_rows(train, val_ids, settings.scheme, seed=settings.seed + f)
        yield Fold(f, clean, classes, ev, pos, ~is_val, fit_rows, val_rows, nxt[fit_rows], nxt[val_rows])


def _check_proba(P, fold):
    if P.shape != (len(fold.val_rows), len(fold.classes)):
        raise ValueError(f"fold {fold.index}: expected {(len(fold.val_rows), len(fold.classes))} probabilities, got {P.shape}")
    if not np.isfinite(P).all() or not np.allclose(P.sum(1), 1.0, atol=1e-6):
        raise ValueError(f"fold {fold.index}: probabilities must be finite and sum to 1 per row")


def cross_validate(fit_predict, settings=CVSettings(), train=None):
    """Score `fit_predict` on every fold and pool the out-of-fold predictions."""
    train = load_train() if train is None else train
    P, y, rows, fold_of = [], [], [], []
    for fold in iter_folds(train, settings):
        t0 = time.time()
        p = fit_predict(fold)
        _check_proba(p, fold)
        print(f"fold {fold.index}: log loss {log_loss(p, fold.y_val):.4f}  ({time.time() - t0:.0f}s)")
        P.append(p), y.append(fold.y_val), rows.append(fold.val_rows), fold_of.append(np.full(len(p), fold.index))
    return CVResult(np.vstack(P), np.concatenate(y), np.concatenate(rows), np.concatenate(fold_of),
                    event_vocabulary(train))
