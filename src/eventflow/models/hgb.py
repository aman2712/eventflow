"""Histogram gradient boosting on the hand-built history features (the classical model)."""
import fnmatch

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ..features import CATEGORICAL, GROUPS, NEVER_SEEN, build_history_features, columns_for
from ..fitted_features import FITTED, FITTED_GROUPS, build_fitted_features
from ..metrics import to_full_proba
from ..splits import SEED

# Settings used for every run before Stage 3 tuning (DECISIONS.md D8); `hgb` overrides them.
HGB_DEFAULTS = dict(learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=1.0)


def make_hgb(cols, seed=SEED, max_iter=300, **hgb):
    return HistGradientBoostingClassifier(
        max_iter=max_iter, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
        random_state=seed, categorical_features=[c in CATEGORICAL for c in cols], **{**HGB_DEFAULTS, **hgb})


def fit_predict_columns(X_fit, y_fit, X_val, cols, n_classes, seed=SEED, max_iter=300, **hgb):
    """Train on `cols` of X_fit and return full (n_val, n_classes) probabilities for X_val."""
    model = make_hgb(cols, seed, max_iter, **hgb).fit(X_fit[cols], y_fit)
    return to_full_proba(model.predict_proba(X_val[cols]), model.classes_, n_classes)


def select_columns(X, groups, drop=(), recency_cap=None):
    """Columns of `groups`, minus any matching a `drop` pattern (fnmatch). With recency_cap, the
    events-since columns are capped in place (never-seen counts as the cap)."""
    cols = [c for c in columns_for(X, groups) if not any(fnmatch.fnmatch(c, p) for p in drop)]
    if recency_cap:
        for c in cols:
            if c.startswith("since_"):
                X[c] = np.minimum(X[c].replace(NEVER_SEEN, recency_cap), recency_cap)
    return cols


def build_features(fold, rows, groups, seed=SEED):
    """History features plus any fitted groups (fitted_features.py) for the given rows."""
    plain = [g for g in groups if g not in FITTED_GROUPS]
    fitted = [g for g in groups if g in FITTED_GROUPS]
    X = build_history_features(fold.clean, fold.classes, rows, plain)
    if fitted:
        F = build_fitted_features(fold, fitted, rows, seed)
        group_of = {**X.attrs["groups"], **F.attrs["groups"]}
        X = pd.concat([X, F], axis=1)
        X.attrs["groups"] = group_of
    return X


def history_matrix(fold, groups=GROUPS, without=(), fitted=(), seed=SEED, drop=(), recency_cap=None):
    """Features of the fold's fit rows then validation rows, and the columns a classical model uses.

    groups        features.py groups, and fitted_features.FITTED_GROUPS names, to use
    without       groups to remove (leave-one-out ablations, DECISIONS.md D9 and D10)
    fitted        extra representations from fitted_features.FITTED (the D10 audit)
    drop, recency_cap   trims inside the groups (select_columns)
    """
    groups = [g for g in groups if g not in without]
    rows = np.r_[fold.fit_rows, fold.val_rows]
    X = build_features(fold, rows, groups, seed).reset_index(drop=True)
    cols = select_columns(X, groups, drop, recency_cap)
    extras = [FITTED[name](fold, rows) for name in fitted]
    return pd.concat([X, *extras], axis=1), cols + [c for extra in extras for c in extra.columns]


def hgb_fit_predict(fold, groups=GROUPS, without=(), fitted=(), max_iter=300, seed=SEED, hgb=None, drop=(),
                    recency_cap=None):
    """Runner adapter (see evaluate.py). `hgb` overrides HGB_DEFAULTS (tuned settings, D13 and D16);
    the other arguments choose the features (history_matrix)."""
    X, cols = history_matrix(fold, groups, without, fitted, seed, drop, recency_cap)
    n = len(fold.fit_rows)
    return fit_predict_columns(X.iloc[:n], fold.y_fit, X.iloc[n:], cols, len(fold.classes), seed, max_iter,
                               **(hgb or {}))
