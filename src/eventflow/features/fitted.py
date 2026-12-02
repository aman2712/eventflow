"""Features learned from a fold's training sequences, rather than fixed formulas.

history.py computes every column with a fixed formula from a row's own past, so it needs no fitting.
The representations here come from a model fitted on the training part of a fold, so they are built
per fold. They use only events up to the row itself. Neither kind improved the classical model, but
both stay so the experiments that tested them can be rerun. They came from two separate studies,
each with its own version:

EXTRAS: extra columns, named in a config as `params.extras` (the all-rows feature audit)
  ngram   next-event probabilities of a 4-gram model (14 columns). Training rows get out-of-fold
          values over inner sequence folds, so no row is described by a model trained on its own
          target; validation rows use a model fitted on all training rows.
  regime  an 8-state hidden Markov model (models/hmm.py) fitted on all training sequences: the
          probability of each hidden regime given the events so far (8 columns) and the HMM's own
          next-event distribution (14 columns).

FITTED_GROUPS: feature groups named in `params.groups` (the Stage 3 feature follow-up)
  regime       8 columns: filtered regime probabilities from an HMM fitted on 2,000 training
               sequences, used in-sample for training rows (8 states and 14 symbols leave little
               room to overfit).
  ngram_stack  14 columns: the smoothed 3-gram's next-event distribution, out-of-fold for training
               rows as above.
"""
import numpy as np
import pandas as pd

from ..data import SEQ_ID
from ..models.hmm import DiscreteHMM, pad_sequences
from ..models.ngram import NGramModel, context_matrix
from ..splits import SEED
from .history import SequenceIndex, short_name

INNER_FOLDS = 5
NGRAM_BETA = 8.0

EXTRA_NGRAM_ORDER = 4
EXTRA_REGIME_STATES, EXTRA_REGIME_EM_ITERATIONS = 8, 60

FITTED_GROUPS = ["regime", "ngram_stack"]
GROUP_REGIME_STATES, GROUP_REGIME_FIT_SEQUENCES, GROUP_REGIME_EM_ITERATIONS = 8, 2000, 60
GROUP_NGRAM_ORDER = 3


# --- EXTRAS ----------------------------------------------------------------------------------------

def ngram_probabilities(fold, rows):
    """Out-of-fold 4-gram next-event probabilities for `rows` (fit rows, then validation rows)."""
    k = len(fold.classes)
    contexts = context_matrix(fold.ev, fold.pos, EXTRA_NGRAM_ORDER)
    P = np.full((len(fold.ev), k), np.nan)
    inner = _inner_fold_of_fit_rows(fold)
    for g in range(INNER_FOLDS):
        fit, held = fold.fit_rows[inner != g], fold.fit_rows[inner == g]
        model = NGramModel(EXTRA_NGRAM_ORDER, NGRAM_BETA, k).fit(contexts[fit], fold.y_fit[inner != g])
        P[held] = model.predict_proba(contexts[held])
    model = NGramModel(EXTRA_NGRAM_ORDER, NGRAM_BETA, k).fit(contexts[fold.fit_rows], fold.y_fit)
    P[fold.val_rows] = model.predict_proba(contexts[fold.val_rows])
    return pd.DataFrame(P[rows], columns=[f"ngram_p_{c}" for c in fold.classes])


def regime_probabilities(fold, rows):
    """Filtered HMM regime probabilities and the HMM's next-event distribution for `rows`."""
    idx = SequenceIndex(fold.clean)
    hmm = DiscreteHMM(EXTRA_REGIME_STATES, len(fold.classes), n_iter=EXTRA_REGIME_EM_ITERATIONS, seed=SEED)
    hmm.fit(pad_sequences(fold.ev, idx.starts, idx.lengths, mask=fold.in_train[idx.starts]))
    alpha = hmm.filtered_states(pad_sequences(fold.ev, idx.starts, idx.lengths))
    row_sequence = np.repeat(np.arange(len(idx.starts)), idx.lengths)
    regime = alpha[row_sequence[rows], idx.pos[rows]]          # P(regime now | events so far)
    next_event = regime @ hmm.A_ @ hmm.B_
    columns = [f"regime_{s}" for s in range(EXTRA_REGIME_STATES)] + [f"hmm_p_{c}" for c in fold.classes]
    return pd.DataFrame(np.hstack([regime, next_event]), columns=columns)


EXTRAS = {"ngram": ngram_probabilities, "regime": regime_probabilities}


def _inner_fold_of_fit_rows(fold):
    """Inner fold (0..INNER_FOLDS-1) of every fit row, assigned by whole training sequence."""
    seq = fold.clean[SEQ_ID].to_numpy()[fold.fit_rows]
    ids = np.unique(seq)
    inner_of = dict(zip(ids, np.random.default_rng(SEED).permutation(len(ids)) % INNER_FOLDS))
    return np.array([inner_of[s] for s in seq])


# --- FITTED_GROUPS ---------------------------------------------------------------------------------

def build_fitted_features(fold, groups, rows, seed=0):
    """Feature table for `rows` (in that order) and the requested FITTED_GROUPS."""
    columns, group_of = {}, {}
    if "regime" in groups:
        posteriors = regime_posteriors(fold, seed)
        for j in range(posteriors.shape[1]):
            columns[f"regime_{j}"] = posteriors[rows, j].astype(np.float32)
            group_of[f"regime_{j}"] = "regime"
    if "ngram_stack" in groups:
        probs = ngram_stack(fold, seed)
        for j, c in enumerate(fold.classes):
            name = f"ng{GROUP_NGRAM_ORDER}_{short_name(c)}"
            columns[name] = probs[rows, j].astype(np.float32)
            group_of[name] = "ngram_stack"
    X = pd.DataFrame(columns)
    X.attrs["groups"] = group_of
    return X


def regime_posteriors(fold, seed=0, n_states=GROUP_REGIME_STATES, fit_seqs=GROUP_REGIME_FIT_SEQUENCES,
                      n_iter=GROUP_REGIME_EM_ITERATIONS):
    """(n_rows, n_states) filtered regime probabilities for every row of fold.clean."""
    idx = SequenceIndex(fold.clean)
    train_sequences = np.flatnonzero(fold.in_train[idx.starts])
    rng = np.random.default_rng(seed + fold.index)
    chosen = np.zeros(len(idx.starts), bool)
    chosen[rng.choice(train_sequences, min(fit_seqs, len(train_sequences)), replace=False)] = True
    hmm = DiscreteHMM(n_states, len(fold.classes), n_iter=n_iter, seed=seed).fit(
        pad_sequences(fold.ev, idx.starts, idx.lengths, chosen))
    alpha = hmm.filtered_states(pad_sequences(fold.ev, idx.starts, idx.lengths))
    row_sequence = np.repeat(np.arange(len(idx.starts)), idx.lengths)
    return alpha[row_sequence, idx.pos]


def ngram_stack(fold, seed=0, order=GROUP_NGRAM_ORDER, beta=NGRAM_BETA, inner_folds=INNER_FOLDS):
    """(n_rows, n_classes) n-gram next-event probabilities for every row, out-of-sample for training rows."""
    k = len(fold.classes)
    contexts = context_matrix(fold.ev, fold.pos, order)
    seq = fold.clean[SEQ_ID].to_numpy()
    trainable = fold.in_train & (fold.next_ev >= 0)

    out = np.zeros((len(seq), k))
    model = NGramModel(order, beta, k).fit(contexts[trainable], fold.next_ev[trainable])
    out[~fold.in_train] = model.predict_proba(contexts[~fold.in_train])

    train_ids = np.unique(seq[fold.in_train])
    rng = np.random.default_rng(seed + 100 + fold.index)
    inner_of = dict(zip(rng.permutation(train_ids), np.arange(len(train_ids)) % inner_folds))
    inner = np.array([inner_of.get(s, -1) for s in seq])
    for g in range(inner_folds):
        fit = trainable & (inner != g)
        model = NGramModel(order, beta, k).fit(contexts[fit], fold.next_ev[fit])
        out[inner == g] = model.predict_proba(contexts[inner == g])
    return out
