"""Histogram gradient boosting on the hand-built history features (the classical model)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ..features import CATEGORICAL, GROUPS, build_history_features, columns_for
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


def hgb_fit_predict(fold, groups=GROUPS, max_iter=300, seed=SEED):
    """Runner adapter (see evaluate.py)."""
    X = build_history_features(fold.clean, fold.classes, np.r_[fold.fit_rows, fold.val_rows], groups)
    n = len(fold.fit_rows)
    return fit_predict_columns(X.iloc[:n], fold.y_fit, X.iloc[n:], columns_for(X, groups), len(fold.classes),
                               seed, max_iter)
