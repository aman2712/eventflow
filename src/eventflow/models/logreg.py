"""Multinomial logistic regression on the same history features (the simple classical model).

It sees exactly the inputs of the gradient-boosting model (models/hgb.py), so comparing the two
separates what the features carry from what the trees add by combining them. A linear model
needs the inputs prepared in ways the trees do not:

  categorical columns   (current and lagged events, device family, firmware channel) one-hot
  numeric columns       mapped to a normal distribution by their training quantiles, so heavy
                        tails and "never seen" sentinels (e.g. 999 events since) do not dominate;
                        missing values (an event that has not happened yet) become 0, the
                        training median, plus one indicator column each

Every step is fitted on the fold's training rows only. C, the inverse L2 strength, is the one
hyperparameter tuned (slurm/logreg.sh, DECISIONS.md D17).
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

from ..features import CATEGORICAL, GROUPS
from ..metrics import to_full_proba
from ..splits import SEED
from .hgb import history_matrix

QUANTILES, QUANTILE_SAMPLE = 256, 200_000


def make_logreg(cols, C=1.0, max_iter=3000, seed=SEED):
    categorical = [c for c in cols if c in CATEGORICAL]
    numeric = [c for c in cols if c not in CATEGORICAL]
    prepare = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", make_pipeline(
            QuantileTransformer(n_quantiles=QUANTILES, output_distribution="normal",
                                subsample=QUANTILE_SAMPLE, random_state=seed),
            SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True)), numeric),
    ])
    return make_pipeline(prepare, LogisticRegression(C=C, max_iter=max_iter))


def logreg_fit_predict(fold, groups=GROUPS, without=(), fitted=(), C=1.0, max_iter=3000, seed=SEED):
    """Runner adapter (see evaluate.py)."""
    X, cols = history_matrix(fold, groups, without, fitted, seed)
    n = len(fold.fit_rows)
    model = make_logreg(cols, C, max_iter, seed).fit(X.iloc[:n][cols], fold.y_fit)
    steps = model[-1].n_iter_.max()
    if steps >= max_iter:
        print(f"fold {fold.index}: logistic regression stopped at max_iter={max_iter} before converging")
    return to_full_proba(model.predict_proba(X.iloc[n:][cols]), model.classes_, len(fold.classes))
