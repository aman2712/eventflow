"""Feature groups that need a model fitted inside each fold (DECISIONS.md D11).

features.py builds groups that learn nothing from data. The groups here do learn, so they are
built per fold from that fold's training sequences only, and they stay causal: a row's values
use events at or before that row.

  regime       8 columns: filtered posterior P(hidden regime now | events so far) from a discrete
               HMM fitted on training sequences (EDA.md section 4). Low capacity (8 states,
               14 symbols), so it is fitted once per fold and used in-sample for training rows.
  ngram_stack  14 columns: the smoothed 3-gram's next-event distribution. A 3-gram can memorise
               its training rows, so training rows get predictions from inner folds that never
               saw their sequence; validation rows get the 3-gram fitted on all training rows.
"""
import numpy as np
import pandas as pd

from .data import SEQ_ID
from .features import SequenceIndex, _abbrev

# models/ imports this module (via hgb.py), so the model classes are imported inside the functions.

FITTED_GROUPS = ["regime", "ngram_stack"]
HMM_STATES, HMM_FIT_SEQS, HMM_ITER = 8, 2000, 60
NGRAM_ORDER, NGRAM_BETA, INNER_FOLDS = 3, 8.0, 5


def _training_rows(fold):
    """Rows of sequences outside the validation fold."""
    seq = fold.clean[SEQ_ID].to_numpy()
    return ~np.isin(seq, np.unique(seq[fold.val_rows]))


def regime_posteriors(fold, seed=0, n_states=HMM_STATES, fit_seqs=HMM_FIT_SEQS, n_iter=HMM_ITER):
    """(n_rows, n_states) filtered regime probabilities for every row of fold.clean."""
    from .models.hmm import DiscreteHMM, pad_sequences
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


def ngram_stack(fold, seed=0, order=NGRAM_ORDER, beta=NGRAM_BETA, inner_folds=INNER_FOLDS):
    """(n_rows, n_classes) out-of-sample n-gram next-event probabilities for every row."""
    from .models.ngram import NGramModel, context_matrix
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
            columns[f"ng{NGRAM_ORDER}_{_abbrev(c)}"] = probs[rows, j].astype(np.float32)
            group_of[f"ng{NGRAM_ORDER}_{_abbrev(c)}"] = "ngram_stack"
    X = pd.DataFrame(columns)
    X.attrs["groups"] = group_of
    return X
