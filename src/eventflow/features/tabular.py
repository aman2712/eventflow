"""The feature table of the classical models (gradient boosting, logistic regression).

`tabular_features(fold, ...)` returns the features of a fold's fit rows followed by its validation
rows, and the columns a model should use. Each feature group is built once per fold and kept in
`fold.cache`, so a study that tries many feature sets on the same folds builds every group once.
"""
import fnmatch

import numpy as np
import pandas as pd

from ..splits import SEED
from .fitted import EXTRAS, FITTED_GROUPS, build_fitted_features
from .history import GROUPS, NEVER_SEEN, build_history_features


def tabular_features(fold, groups=GROUPS, without=(), extras=(), seed=SEED, drop=(), recency_cap=None):
    """(feature table, columns to use) for the fold's fit rows, then its validation rows.

    groups        history.py groups and FITTED_GROUPS to use, in this order
    without       groups to leave out (leave-one-out ablations)
    extras        extra representations from fitted.EXTRAS, appended after the groups
    drop          fnmatch patterns of columns to leave out of the chosen groups
    recency_cap   cap the events-since columns at this value (never seen counts as the cap)
    seed          seeds the fitted groups
    """
    groups = [g for g in groups if g not in without]
    group_parts = [_cached_group(fold, g, seed) for g in groups]
    extra_parts = [_cached(fold, ("extra", name), lambda name=name: EXTRAS[name](fold, _rows(fold))) for name in extras]
    X = pd.concat(group_parts + extra_parts, axis=1)
    columns = [c for part in group_parts for c in part.columns if not any(fnmatch.fnmatch(c, p) for p in drop)]
    if recency_cap:                       # X is a new table, so the cached groups stay untouched
        for c in columns:
            if c.startswith("since_"):
                X[c] = np.minimum(X[c].replace(NEVER_SEEN, recency_cap), recency_cap)
    return X, columns + [c for part in extra_parts for c in part.columns]


def split_rows(fold, X):
    """(fit rows, validation rows) of a table built by tabular_features."""
    n = len(fold.fit_rows)
    return X.iloc[:n], X.iloc[n:]


def _cached_group(fold, group, seed):
    if group in FITTED_GROUPS:
        return _cached(fold, ("fitted", group, seed),
                       lambda: build_fitted_features(fold, [group], _rows(fold), seed))
    return _cached(fold, ("history", group),
                   lambda: build_history_features(fold.clean, fold.classes, _rows(fold), [group]))


def _cached(fold, key, build):
    if key not in fold.cache:
        fold.cache[key] = build().reset_index(drop=True)
    return fold.cache[key]


def _rows(fold):
    return np.r_[fold.fit_rows, fold.val_rows]
