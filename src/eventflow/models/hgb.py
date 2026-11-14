"""Histogram gradient boosting on the hand-built history features (the classical model)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ..features import CATEGORICAL, GROUPS, build_history_features, columns_for
from ..fitted_features import FITTED
from ..metrics import to_full_proba
from ..splits import SEED


def make_hgb(cols, seed=SEED, max_iter=300):
    return HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=seed,
        categorical_features=[c in CATEGORICAL for c in cols])


def fit_predict_columns(X_fit, y_fit, X_val, cols, n_classes, seed=SEED, max_iter=300):
    """Train on `cols` of X_fit and return full (n_val, n_classes) probabilities for X_val."""
    model = make_hgb(cols, seed, max_iter).fit(X_fit[cols], y_fit)
    return to_full_proba(model.predict_proba(X_val[cols]), model.classes_, n_classes)


def hgb_fit_predict(fold, groups=GROUPS, without=(), fitted=(), max_iter=300, seed=SEED):
    """Runner adapter (see evaluate.py).

    groups   features.py groups to use; `without` removes some of them (leave-one-out ablations)
    fitted   representations from fitted_features.FITTED, learned on this fold's training part
    """
    groups = [g for g in groups if g not in without]
    rows = np.r_[fold.fit_rows, fold.val_rows]
    X = build_history_features(fold.clean, fold.classes, rows, groups).reset_index(drop=True)
    extras = [FITTED[name](fold, rows) for name in fitted]
    cols = columns_for(X, groups) + [c for extra in extras for c in extra.columns]
    X = pd.concat([X, *extras], axis=1)
    n = len(fold.fit_rows)
    return fit_predict_columns(X.iloc[:n], fold.y_fit, X.iloc[n:], cols, len(fold.classes), seed, max_iter)
