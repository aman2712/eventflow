"""The frozen preprocessing and feature set every baseline and model builds on (DECISIONS.md D14).

Version `pipeline-v1`. Import from here instead of re-typing settings, so every new model is
scored on exactly the same cleaned data, features and validation:

    from eventflow import pipeline
    from eventflow.evaluate import cross_validate

    res = cross_validate(my_fit_predict, pipeline.cv_settings("tree"))   # or "deep"
    # inside my_fit_predict(fold): X = pipeline.tree_features(fold, rows)

What is frozen:
  preprocessing  cleaning.Cleaner with its defaults (D3 dead columns dropped, D4 spikes -> missing
                 then clipped, D5 causal forward-fill with masks, probe fusion, gap features)
  validation     5 folds by sequence, test_like_plus cut-offs (D1)
  burn-in        30 for tree / table / linear models (D2); none for sequence models (D12)
  tree features  all ten features.GROUPS (D13), with the tuned gradient-boosting settings below
  deep inputs    sequences.SequenceEncoder channels, unchanged
Not used: the fold-fitted groups (HMM regimes, stacked 3-gram), trims, D8's 3-group selection (D13).
"""
from functools import partial

from .cleaning import Cleaner
from .evaluate import CVSettings
from .features import GROUPS
from .splits import BURN_IN

VERSION = "pipeline-v1"

CLEANER_ARGS = {}                         # Cleaner defaults: drop_noise=True, spike_z=6.0
TREE_GROUPS = list(GROUPS)                # all ten default groups
TREE_MAX_FIT_ROWS = 120_000               # per fold, as in every feature study (D8, D13)
TREE_BURN_IN = BURN_IN                    # 30
DEEP_BURN_IN = None                       # sequence models train on every target (D12)
HGB_MAX_ITER = 1000
HGB_PARAMS = dict(learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=1.0,
                  max_features=0.5)       # tuned in D13 (results/stage3/tuning.csv)


def cv_settings(family="tree"):
    """Validation settings for a model family: "tree" (any model on the history features, the
    transition table, n-grams, linear models) or "deep" (sequence models)."""
    make_cleaner = partial(Cleaner, **CLEANER_ARGS)
    if family == "tree":
        return CVSettings(burn_in=TREE_BURN_IN, max_fit_rows=TREE_MAX_FIT_ROWS, make_cleaner=make_cleaner)
    if family == "deep":
        return CVSettings(burn_in=DEEP_BURN_IN, make_cleaner=make_cleaner)
    raise ValueError(f"family must be 'tree' or 'deep', not {family!r}")


def tree_features(fold, rows):
    """The frozen history-feature table for the given row numbers of a fold."""
    from .features import build_history_features
    return build_history_features(fold.clean, fold.classes, rows, TREE_GROUPS)


def hgb_params():
    """Keyword arguments for models.hgb.hgb_fit_predict that give the frozen gradient-boosting model."""
    return {"groups": TREE_GROUPS, "max_iter": HGB_MAX_ITER, "hgb": dict(HGB_PARAMS)}
