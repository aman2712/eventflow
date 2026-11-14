"""The frozen pipeline (pipeline.py, DECISIONS.md D12) must match the configs its evidence came from.

Run from the repo root with:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow import pipeline  # noqa: E402
from eventflow.features import GROUPS  # noqa: E402
from eventflow.train import settings_from  # noqa: E402


def _config(name):
    return yaml.safe_load((ROOT / "configs" / "stage3" / f"{name}.yaml").read_text())


def test_tree_freeze_matches_the_d11_winner():
    cfg = _config("hgb_tuned_full")
    assert cfg["params"].get("groups", list(GROUPS)) == pipeline.TREE_GROUPS == list(GROUPS)
    assert cfg["params"]["hgb"] == pipeline.HGB_PARAMS
    assert cfg["params"]["max_iter"] == pipeline.HGB_MAX_ITER
    s, frozen = settings_from(cfg), pipeline.cv_settings("tree")
    assert (s.scheme, s.burn_in, s.max_fit_rows, s.n_splits, s.seed) == \
           (frozen.scheme, frozen.burn_in, frozen.max_fit_rows, frozen.n_splits, frozen.seed)


def test_deep_freeze_matches_the_d10_winner():
    s, frozen = settings_from(_config("gru_burn_in_none")), pipeline.cv_settings("deep")
    assert s.burn_in is None and frozen.burn_in is None
    assert (s.scheme, s.n_splits, s.seed, s.max_fit_rows) == (frozen.scheme, frozen.n_splits, frozen.seed, frozen.max_fit_rows)


def test_hgb_params_are_a_copy():
    p = pipeline.hgb_params()
    p["hgb"]["learning_rate"] = 1.0
    assert pipeline.HGB_PARAMS["learning_rate"] == 0.03
