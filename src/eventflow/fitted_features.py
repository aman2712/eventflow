"""Features that are learned from a fold's training sequences, not fixed formulas.

features.py computes every column from a row's own past with a fixed formula, so it needs no
fitting. The representations here come from a model fitted on the training part of a fold, so
they are built per fold. Both use only events up to the row itself (DECISIONS.md D7), and were
motivated by EDA.md section 4 (hidden regimes) and the n-gram baseline (D1).

Two studies tested them, each with its own variant; both are kept so every logged run reproduces.
Neither helped (D10, D13).

FITTED: extra columns passed as `fitted=[...]` (models/hgb.py), used by the all-rows audit (D10)
  ngram   next-event probabilities of a 4-gram model (14 columns). For training rows they are
          out-of-fold over inner sequence folds, so no row is described by a model that was
          trained on its own target; validation rows use a model fitted on all training rows.
  regime  an 8-state hidden Markov model (models/hmm.py) fitted on all training sequences: the
          probability of each hidden regime given the events so far (8 columns) and the HMM's
          own next-event distribution (14 columns).

FITTED_GROUPS: feature groups named in `groups=[...]`, used by the Stage 3 feature follow-up (D13)
  regime       8 columns: filtered regime probabilities from an HMM fitted on 2,000 training
               sequences, used in-sample for training rows (low capacity: 8 states, 14 symbols).
  ngram_stack  14 columns: the smoothed 3-gram's next-event distribution, out-of-fold for
               training rows as above.
"""
import numpy as np
import pandas as pd

from .data import SEQ_ID
from .features import SequenceIndex, _abbrev
from .models.hmm import DiscreteHMM, pad_sequences
from .models.ngram import NGramModel, context_matrix
from .splits import SEED

NGRAM_ORDER, NGRAM_BETA, INNER_FOLDS = 4, 8.0, 5
REGIME_STATES, REGIME_EM_ITERATIONS = 8, 60


def ngram_probabilities(fold, rows):
    """Out-of-fold 4-gram next-event probabilities for `rows` (fit rows, then validation rows)."""
    k = len(fold.classes)
    contexts = context_matrix(fold.ev, fold.pos, NGRAM_ORDER)
    P = np.full((len(fold.ev), k), np.nan)
    inner = _inner_fold_of_fit_rows(fold)
    for g in range(INNER_FOLDS):
        model = NGramModel(NGRAM_ORDER, NGRAM_BETA, k).fit(contexts[fold.fit_rows[inner != g]], fold.y_fit[inner != g])
        P[fold.fit_rows[inner == g]] = model.predict_proba(contexts[fold.fit_rows[inner == g]])
    model = NGramModel(NGRAM_ORDER, NGRAM_BETA, k).fit(contexts[fold.fit_rows], fold.y_fit)
    P[fold.val_rows] = model.predict_proba(contexts[fold.val_rows])
    return pd.DataFrame(P[rows], columns=[f"ngram_p_{c}" for c in fold.classes])


def regime_probabilities(fold, rows):
    """Filtered HMM regime probabilities and the HMM's next-event distribution for `rows`."""
    idx = SequenceIndex(fold.clean)
    hmm = DiscreteHMM(REGIME_STATES, len(fold.classes), n_iter=REGIME_EM_ITERATIONS, seed=SEED)
    hmm.fit(pad_sequences(fold.ev, idx.starts, idx.lengths, mask=fold.in_train[idx.starts]))
    alpha = hmm.filtered_states(pad_sequences(fold.ev, idx.starts, idx.lengths))
    row_sequence = np.repeat(np.arange(len(idx.starts)), idx.lengths)
    regime = alpha[row_sequence[rows], idx.pos[rows]]          # P(regime now | events so far)
    next_event = regime @ hmm.A_ @ hmm.B_
    columns = [f"regime_{s}" for s in range(REGIME_STATES)] + [f"hmm_p_{c}" for c in fold.classes]
    return pd.DataFrame(np.hstack([regime, next_event]), columns=columns)


FITTED = {"ngram": ngram_probabilities, "regime": regime_probabilities}


def _inner_fold_of_fit_rows(fold):
    """Inner fold (0..INNER_FOLDS-1) of every fit row, assigned by whole training sequence."""
    seq = fold.clean[SEQ_ID].to_numpy()[fold.fit_rows]
    ids = np.unique(seq)
    shuffled = dict(zip(ids, np.random.default_rng(SEED).permutation(len(ids)) % INNER_FOLDS))
    return np.array([shuffled[s] for s in seq])


FITTED_GROUPS = ["regime", "ngram_stack"]
HMM_STATES, HMM_FIT_SEQS, HMM_ITER = 8, 2000, 60
STACK_ORDER = 3


def _training_rows(fold):
    """Rows of sequences outside the validation fold."""
    seq = fold.clean[SEQ_ID].to_numpy()
    return ~np.isin(seq, np.unique(seq[fold.val_rows]))


def regime_posteriors(fold, seed=0, n_states=HMM_STATES, fit_seqs=HMM_FIT_SEQS, n_iter=HMM_ITER):
    """(n_rows, n_states) filtered regime probabilities for every row of fold.clean."""
    idx = SequenceIndex(fold.clean)
    train_row = _training_rows(fold)
    train_seq = np.flatnonzero(train_row[idx.starts])
    rng = np.random.default_rng(seed + fold.index)
    chosen = np.zeros(len(idx.starts), bool)
    chosen[rng.choice(train_seq, min(fit_seqs, len(train_seq)), replace=False)] = True
    hmm = DiscreteHMM(n_states, len(fold.classes), n_iter=n_iter, seed=seed).fit(
        pad_sequences(fold.ev, idx.starts, idx.lengths, chosen))
    X_all = pad_sequences(fold.ev, idx.starts, idx.lengths)
    alpha, *_ = hmm._forward(X_all)                     # alpha[:, t] = P(state_t | events 0..t)
    row_seq = np.repeat(np.arange(len(idx.starts)), idx.lengths)
    return alpha[row_seq, idx.pos]


def ngram_stack(fold, seed=0, order=STACK_ORDER, beta=NGRAM_BETA, inner_folds=INNER_FOLDS):
    """(n_rows, n_classes) out-of-sample n-gram next-event probabilities for every row."""
    K = len(fold.classes)
    C = context_matrix(fold.ev, fold.pos, order)
    seq = fold.clean[SEQ_ID].to_numpy()
    nxt = np.r_[fold.ev[1:], -1]
    nxt[np.r_[seq[1:] != seq[:-1], True]] = -1
    train_row = _training_rows(fold)
    has_target = nxt >= 0

    out = np.zeros((len(seq), K))
    full = NGramModel(order, beta, K).fit(C[train_row & has_target], nxt[train_row & has_target])
    out[~train_row] = full.predict_proba(C[~train_row])

    train_ids = np.unique(seq[train_row])
    rng = np.random.default_rng(seed + 100 + fold.index)
    inner_of = dict(zip(rng.permutation(train_ids), np.arange(len(train_ids)) % inner_folds))
    inner = np.array([inner_of.get(s, -1) for s in seq])
    for k in range(inner_folds):
        fit = train_row & has_target & (inner != k)
        model = NGramModel(order, beta, K).fit(C[fit], nxt[fit])
        here = inner == k
        out[here] = model.predict_proba(C[here])
    return out


def build_fitted_features(fold, groups, rows, seed=0):
    """Feature frame (rows in the given order) for the requested fitted groups."""
    columns, group_of = {}, {}
    if "regime" in groups:
        post = regime_posteriors(fold, seed)
        for j in range(post.shape[1]):
            columns[f"regime_{j}"] = post[rows, j].astype(np.float32)
            group_of[f"regime_{j}"] = "regime"
    if "ngram_stack" in groups:
        probs = ngram_stack(fold, seed)
        for j, c in enumerate(fold.classes):
            columns[f"ng{STACK_ORDER}_{_abbrev(c)}"] = probs[rows, j].astype(np.float32)
            group_of[f"ng{STACK_ORDER}_{_abbrev(c)}"] = "ngram_stack"
    X = pd.DataFrame(columns)
    X.attrs["groups"] = group_of
    return X
