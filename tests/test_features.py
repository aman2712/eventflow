"""Guards for the model inputs: causal history features, the cached feature table, n-grams, metrics."""
import numpy as np
import pandas as pd

from eventflow.cleaning import Cleaner
from eventflow.data import CUT_FROM_END, EVENT, IDX, SEQ_ID
from eventflow.features.history import (AUDIT_DROPPED, GROUPS, SequenceIndex, build_history_features,
                                        columns_for)
from eventflow.features.tabular import split_rows, tabular_features
from eventflow.metrics import log_loss, nll, paired_difference
from eventflow.models.ngram import NGramModel, context_matrix
from eventflow.splits import SCHEMES, make_folds, prediction_rows

from conftest import CLASSES, TRAIN, first_fold, small

SMALL = small(150)
_ids = SMALL[SEQ_ID].drop_duplicates()


def test_history_features_are_causal():
    """Features at row r must not change when every row after r is deleted."""
    cl = Cleaner().fit(SMALL)
    for sid in _ids.iloc[:5]:
        seq = SMALL[SMALL[SEQ_ID] == sid]
        full = build_history_features(cl.transform(seq), CLASSES)
        for p in (40, 97, len(seq) - 31):
            cut = build_history_features(cl.transform(seq.iloc[:p]), CLASSES)
            pd.testing.assert_frame_equal(full.iloc[:p].reset_index(drop=True), cut.reset_index(drop=True))


def test_feature_groups_cover_all_columns():
    X = build_history_features(Cleaner(drop_noise=False).fit(SMALL).transform(SMALL), CLASSES)
    assert sum(len(columns_for(X, [g])) for g in GROUPS + [AUDIT_DROPPED]) == X.shape[1]
    default = columns_for(X, GROUPS)
    assert not any("telemetry" in c or "operator_group" in c or "shift_code" in c for c in default)


def test_decayed_sum_matches_its_recursion():
    seq = SMALL[SMALL[SEQ_ID].isin(_ids.iloc[:3])].reset_index(drop=True)
    idx = SequenceIndex(seq)
    x = np.random.default_rng(0).random(idx.n)
    expected = np.empty(idx.n)
    for r in range(idx.n):
        expected[r] = x[r] + (0.8 * expected[r - 1] if idx.pos[r] > 0 else 0.0)
    assert np.allclose(idx.decayed_sum(x, 0.8), expected)


def test_transition_shares_are_distributions():
    X = build_history_features(Cleaner().fit(SMALL).transform(SMALL), CLASSES, groups=["transitions"])
    shares = X[[c for c in X.columns if c != "trans_n"]].to_numpy()
    seen = X["trans_n"].to_numpy() > 0
    assert np.allclose(shares[seen].sum(1), 1) and np.isnan(shares[~seen]).all()


def test_ngram_returns_distributions_and_beats_prior():
    ev = SMALL[EVENT].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    pos = SMALL[IDX].to_numpy()
    s = SMALL[SEQ_ID].to_numpy()
    y = np.r_[ev[1:], -1]
    ok = np.r_[s[1:] == s[:-1], False]
    C = context_matrix(ev, pos, 3)
    m3 = NGramModel(3, 8.0, len(CLASSES)).fit(C[ok], y[ok])
    m0 = NGramModel(0, 8.0, len(CLASSES)).fit(C[ok], y[ok])
    P3, P0 = m3.predict_proba(C[ok]), m0.predict_proba(C[ok])
    assert np.allclose(P3.sum(1), 1) and (P3 > 0).all()
    assert log_loss(P3, y[ok]) < log_loss(P0, y[ok])
    assert (C[pos == 0][:, :-1] == -1).all()          # no context leaks across sequence starts


def test_prediction_rows_match_their_definitions():
    folds = make_folds(TRAIN)
    val = set(folds.loc[folds.fold == 0, SEQ_ID])
    L = TRAIN.groupby(SEQ_ID).size()
    s = TRAIN[SEQ_ID].to_numpy()
    pos = TRAIN[IDX].to_numpy()
    for scheme in SCHEMES:
        r = prediction_rows(TRAIN, val, scheme)
        assert set(s[r]) <= val and (s[r] == s[r + 1]).all()        # a next event exists in the same sequence
        if scheme.startswith("test_like"):
            assert ((pos[r] + 1) >= 90).all() and ((pos[r] + 1) <= 220).all()
    r = prediction_rows(TRAIN, val, "test_like")
    assert (pos[r] + 1 == L.loc[s[r]].to_numpy() - CUT_FROM_END).all()


def test_metrics_match_sklearn_and_pairing():
    from sklearn.metrics import log_loss as sk_log_loss
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(14), size=500)
    y = rng.integers(0, 14, 500)
    assert abs(log_loss(P, y) - sk_log_loss(y, P, labels=list(range(14)))) < 1e-9
    d, se = paired_difference(P, P, y)
    assert d == 0 and se == 0
    assert np.allclose(nll(P, y), -np.log(P[np.arange(500), y] / P.sum(1)))


def test_hmm_fits_and_predicts_valid_probabilities():
    from eventflow.models.hmm import DiscreteHMM, pad_sequences
    ev = SMALL[EVENT].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    s = SMALL[SEQ_ID].to_numpy()
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(s)])
    X = pad_sequences(ev, starts, lengths)
    assert (X[np.arange(len(lengths)), lengths - 1] >= 0).all() and (X == -1).sum() == X.size - lengths.sum()
    h1 = DiscreteHMM(1, len(CLASSES), n_iter=20).fit(X)
    h4 = DiscreteHMM(4, len(CLASSES), n_iter=20).fit(X)
    for h in (h1, h4):
        assert np.allclose(h.A_.sum(1), 1) and np.allclose(h.B_.sum(1), 1) and np.isclose(h.pi_.sum(), 1)
    assert h4.train_loglik_ > h1.train_loglik_            # more states fit the training data better
    ll, cnt = h4.next_event_logloss(X)
    assert np.isfinite(ll) and cnt > 0


def test_tabular_features_equal_the_history_features_of_the_fold_rows():
    fold = first_fold()
    X, columns = tabular_features(fold, ["current", "counts", "recency"])
    direct = build_history_features(fold.clean, fold.classes, np.r_[fold.fit_rows, fold.val_rows],
                                    ["current", "counts", "recency"])
    pd.testing.assert_frame_equal(X[columns], direct.reset_index(drop=True), check_like=False)
    X_fit, X_val = split_rows(fold, X)
    assert len(X_fit) == len(fold.fit_rows) and len(X_val) == len(fold.val_rows)


def test_feature_groups_are_built_once_per_fold_and_never_changed_by_trims():
    fold = first_fold()
    tabular_features(fold, ["counts", "recency"])
    cached = {k: v.copy() for k, v in fold.cache.items()}
    X, columns = tabular_features(fold, ["counts", "recency"], drop=["frac_*_last5"], recency_cap=50)
    assert set(fold.cache) == set(cached)                       # nothing rebuilt
    for key, table in cached.items():
        pd.testing.assert_frame_equal(fold.cache[key], table)   # the cap went to a copy
    assert not any(c.endswith("_last5") for c in columns)
    assert X[[c for c in columns if c.startswith("since_")]].max().max() <= 50


def test_without_and_extras_choose_the_columns():
    fold = first_fold()
    _, all_columns = tabular_features(fold, ["current", "counts"])
    _, without = tabular_features(fold, ["current", "counts"], without=["counts"])
    _, extra = tabular_features(fold, ["current"], extras=["ngram"])
    assert set(without) < set(all_columns) and not any(c.startswith("frac_") for c in without)
    assert sum(c.startswith("ngram_p_") for c in extra) == len(CLASSES)
