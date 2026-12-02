"""Guards for tuning: a trial scores a setting exactly as a run of the config would."""
import numpy as np
import optuna

from eventflow.config import load_yaml, variant_config, with_overrides
from eventflow.experiment import Run, folds_for, run
from eventflow.models.hgb import HGB_DEFAULTS, make_hgb
from eventflow.paths import CONFIG_DIR
from eventflow.tuning import objective, suggest

SPEC = load_yaml(CONFIG_DIR / "studies" / "tuning_hgb.yaml")


def test_settings_reach_the_model_and_unknown_ones_fail():
    import pytest
    model = make_hgb(["x"], learning_rate=0.1)
    assert model.learning_rate == 0.1 and model.max_leaf_nodes == HGB_DEFAULTS["max_leaf_nodes"]
    with pytest.raises(TypeError):
        make_hgb(["x"], max_depthh=3)


def test_the_first_trial_lies_inside_the_search_space():
    study = optuna.create_study()
    study.enqueue_trial(SPEC["first_trial"])
    trial = study.ask()
    assert suggest(trial, SPEC["search"]) == SPEC["first_trial"]
    for name, dist in trial.distributions.items():
        assert dist._contains(dist.to_internal_repr(SPEC["first_trial"][name])), name


def test_a_trial_scores_exactly_what_a_run_scores(isolated_results):
    cfg = variant_config({"base": SPEC["base"], "set": {"params.max_iter": 20}}, {})
    expected = run(Run("check", with_overrides(cfg, SPEC["first_trial"]), sample=150)).logloss
    study = optuna.create_study()
    study.enqueue_trial(SPEC["first_trial"])
    study.optimize(lambda trial: objective(trial, SPEC["search"], cfg, folds_for(cfg, 150)), n_trials=1)
    assert np.isclose(study.trials[0].value, expected)
