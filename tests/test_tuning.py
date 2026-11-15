"""Guards for Stage 3 tuning: a trial scores a setting exactly as train.py would.

Run from the repo root with:  python -m pytest tests -q
"""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import optuna
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.data import SEQ_ID, load_train  # noqa: E402
from eventflow.evaluate import cross_validate  # noqa: E402
from eventflow.models.hgb import HGB_DEFAULTS, hgb_fit_predict, make_hgb  # noqa: E402
from eventflow.train import settings_from  # noqa: E402
from eventflow.tune import STAGE2_SETTINGS, objective, prepare_folds, suggest  # noqa: E402

_train = load_train()
SMALL = _train[_train[SEQ_ID].isin(_train[SEQ_ID].drop_duplicates().iloc[:150])].reset_index(drop=True)
CFG = {"params": {"groups": ["current", "counts", "recency"], "max_iter": 20}}


def test_settings_reach_the_model_and_unknown_ones_fail():
    model = make_hgb(["x"], learning_rate=0.1)
    assert model.learning_rate == 0.1 and model.max_leaf_nodes == HGB_DEFAULTS["max_leaf_nodes"]
    with pytest.raises(TypeError):
        make_hgb(["x"], max_depthh=3)


def test_current_settings_lie_inside_the_search_space():
    study = optuna.create_study()
    study.enqueue_trial(STAGE2_SETTINGS)
    trial = study.ask()
    assert suggest(trial) == STAGE2_SETTINGS
    for name, dist in trial.distributions.items():
        assert dist._contains(dist.to_internal_repr(STAGE2_SETTINGS[name])), name


def test_a_trial_scores_exactly_what_train_py_scores():
    expected = cross_validate(partial(hgb_fit_predict, **CFG["params"]), settings_from(CFG), train=SMALL).logloss
    study = optuna.create_study()
    study.enqueue_trial(STAGE2_SETTINGS)
    folds = prepare_folds(CFG, train=SMALL)
    study.optimize(lambda trial: objective(trial, folds, CFG["params"]["max_iter"]), n_trials=1)
    assert np.isclose(study.trials[0].value, expected)
    assert len(study.trials[0].user_attrs["trees_per_fold"]) == len(folds)
