"""Guards for the fold-fitted features: causal, fitted on training sequences only, never fitted on their own rows."""
from dataclasses import replace

import numpy as np

from eventflow.data import SEQ_ID
from eventflow.features.fitted import EXTRAS, ngram_stack, regime_posteriors
from eventflow.metrics import log_loss
from eventflow.models.ngram import NGramModel, context_matrix

from conftest import K, first_fold

FOLD = first_fold()
SEQ = FOLD.clean[SEQ_ID].to_numpy()


def _without_rows_after(fold, last_kept):
    """A copy of the fold where the first validation sequence loses every row after `last_kept`."""
    victim_rows = np.flatnonzero(SEQ == SEQ[fold.val_rows[0]])
    keep = np.setdiff1d(np.arange(len(SEQ)), victim_rows[victim_rows > last_kept])
    renumber = np.full(len(SEQ), -1)
    renumber[keep] = np.arange(len(keep))
    val_rows = renumber[fold.val_rows]
    next_ev = fold.next_ev[keep].copy()
    next_ev[renumber[last_kept]] = -1                    # the shortened sequence now ends at last_kept
    return replace(fold, clean=fold.clean.iloc[keep].reset_index(drop=True), ev=fold.ev[keep], pos=fold.pos[keep],
                   next_ev=next_ev, in_train=fold.in_train[keep], fit_rows=renumber[fold.fit_rows],
                   val_rows=val_rows[val_rows >= 0], cache={}), keep


def test_regime_and_ngram_groups_are_causal():
    victim_rows = np.flatnonzero(SEQ == SEQ[FOLD.val_rows[0]])
    last_scored = FOLD.val_rows[np.isin(FOLD.val_rows, victim_rows)].max()
    assert last_scored < victim_rows[-1]
    short, keep = _without_rows_after(FOLD, last_scored)
    kept = victim_rows[victim_rows <= last_scored]
    for build, extra in ((regime_posteriors, {"n_iter": 15}), (ngram_stack, {})):
        full, part = build(FOLD, seed=0, **extra), build(short, seed=0, **extra)
        assert np.allclose(full[kept], part[np.searchsorted(keep, kept)], atol=1e-8), build.__name__


def test_extras_use_no_validation_sequences_or_future():
    """Scrambling validation events after each sequence's last prediction point changes nothing."""
    import pandas as pd
    last_scored = pd.Series(FOLD.pos[FOLD.val_rows]).groupby(SEQ[FOLD.val_rows]).max()
    unseen = ~FOLD.in_train & (FOLD.pos > pd.Series(SEQ).map(last_scored).to_numpy())
    scrambled = replace(FOLD, ev=np.where(unseen, (FOLD.ev + 1) % K, FOLD.ev), cache={})
    rows = np.r_[FOLD.fit_rows, FOLD.val_rows]
    for name, build in EXTRAS.items():
        before, after = build(FOLD, rows).to_numpy(), build(scrambled, rows).to_numpy()
        assert np.isfinite(before).all() and np.allclose(before[:, -K:].sum(1), 1), name
        assert unseen.any() and np.allclose(before, after), name


def test_ngram_stack_training_rows_are_out_of_sample():
    probs = ngram_stack(FOLD)
    trainable = FOLD.in_train & (FOLD.next_ev >= 0)
    contexts = context_matrix(FOLD.ev, FOLD.pos, 3)
    in_sample = NGramModel(3, 8.0, K).fit(contexts[trainable], FOLD.next_ev[trainable]).predict_proba(contexts[trainable])
    # an in-sample 3-gram flatters its own rows; the stacked feature must not
    assert log_loss(probs[trainable], FOLD.next_ev[trainable]) > log_loss(in_sample, FOLD.next_ev[trainable]) + 0.01
    assert np.allclose(probs.sum(1), 1)


def test_regime_posteriors_are_distributions():
    posteriors = regime_posteriors(FOLD, n_iter=15)
    assert posteriors.shape == (len(FOLD.clean), 8) and np.allclose(posteriors.sum(1), 1) and (posteriors >= 0).all()
