"""Guards for the fold-fitted feature groups: causal, fitted on training sequences only, no self-fit.

Run from the repo root with:  python -m pytest tests -q
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.data import SEQ_ID, load_train  # noqa: E402
from eventflow.evaluate import CVSettings, iter_folds  # noqa: E402
from eventflow.fitted_features import ngram_stack, regime_posteriors  # noqa: E402
from eventflow.metrics import log_loss  # noqa: E402
from eventflow.models.ngram import NGramModel, context_matrix  # noqa: E402

_train = load_train()
SMALL = _train[_train[SEQ_ID].isin(_train[SEQ_ID].drop_duplicates().iloc[:240])].reset_index(drop=True)
FOLD = next(iter_folds(SMALL, CVSettings(n_splits=3)))


def _truncated_fold(fold, keep_upto):
    """Copy of the fold where one validation sequence loses every row after `keep_upto`."""
    seq = fold.clean[SEQ_ID].to_numpy()
    victim = seq[fold.val_rows[0]]
    rows = np.flatnonzero(seq == victim)
    drop = rows[rows > keep_upto]
    keep = np.setdiff1d(np.arange(len(seq)), drop)
    remap = np.full(len(seq), -1)
    remap[keep] = np.arange(len(keep))
    val = remap[fold.val_rows]
    val = val[val >= 0]
    return replace(fold, clean=fold.clean.iloc[keep].reset_index(drop=True), ev=fold.ev[keep], pos=fold.pos[keep],
                   fit_rows=remap[fold.fit_rows], val_rows=val), keep


def test_regime_and_ngram_features_are_causal():
    seq = FOLD.clean[SEQ_ID].to_numpy()
    victim_rows = np.flatnonzero(seq == seq[FOLD.val_rows[0]])
    # delete everything after the sequence's last prediction point (it must stay a validation sequence)
    cut = FOLD.val_rows[np.isin(FOLD.val_rows, victim_rows)].max()
    assert cut < victim_rows[-1]
    short, keep = _truncated_fold(FOLD, cut)
    upto = victim_rows[victim_rows <= cut]
    for build in (regime_posteriors, ngram_stack):
        full = build(FOLD, seed=0, **({"n_iter": 15} if build is regime_posteriors else {}))
        part = build(short, seed=0, **({"n_iter": 15} if build is regime_posteriors else {}))
        new_index = np.searchsorted(keep, upto)
        assert np.allclose(full[upto], part[new_index], atol=1e-8), build.__name__


def test_ngram_stack_training_rows_are_out_of_sample():
    probs = ngram_stack(FOLD)
    seq = FOLD.clean[SEQ_ID].to_numpy()
    nxt = np.r_[FOLD.ev[1:], -1]
    nxt[np.r_[seq[1:] != seq[:-1], True]] = -1
    train = ~np.isin(seq, np.unique(seq[FOLD.val_rows])) & (nxt >= 0)
    C = context_matrix(FOLD.ev, FOLD.pos, 3)
    in_sample = NGramModel(3, 8.0, 14).fit(C[train], nxt[train]).predict_proba(C[train])
    # an in-sample 3-gram flatters its own rows; the stacked feature must not
    assert log_loss(probs[train], nxt[train]) > log_loss(in_sample, nxt[train]) + 0.01
    assert np.allclose(probs.sum(1), 1)


def test_regime_posteriors_are_distributions():
    post = regime_posteriors(FOLD, n_iter=15)
    assert post.shape == (len(FOLD.clean), 8) and np.allclose(post.sum(1), 1) and (post >= 0).all()
