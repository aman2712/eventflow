"""Histogram gradient boosting on the history features: the main classical model."""
from sklearn.ensemble import HistGradientBoostingClassifier

from ..features.history import CATEGORICAL, GROUPS
from ..features.tabular import split_rows, tabular_features
from ..metrics import to_full_proba
from ..splits import SEED

# The settings of every run before tuning; a config's `params.hgb` overrides them.
HGB_DEFAULTS = dict(learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=1.0)


def make_hgb(columns, seed=SEED, max_iter=300, **hgb):
    """The classifier for these feature columns: early stopping on 10% of the training rows."""
    return HistGradientBoostingClassifier(
        max_iter=max_iter, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=seed,
        categorical_features=[c in CATEGORICAL for c in columns], **{**HGB_DEFAULTS, **hgb})


def hgb_fit_predict(fold, groups=GROUPS, without=(), extras=(), drop=(), recency_cap=None, max_iter=300, seed=SEED,
                    hgb=None):
    """Model function for cv.cross_validate. The first five arguments choose the features
    (features.tabular.tabular_features); `hgb` overrides HGB_DEFAULTS."""
    X, columns = tabular_features(fold, groups, without, extras, seed, drop, recency_cap)
    X_fit, X_val = split_rows(fold, X)
    model = make_hgb(columns, seed, max_iter, **(hgb or {})).fit(X_fit[columns], fold.y_fit)
    return to_full_proba(model.predict_proba(X_val[columns]), model.classes_, len(fold.classes))
