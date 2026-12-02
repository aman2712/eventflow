"""Guards for configs, runs and studies: every study is valid, runs are reused, comparisons are paired."""
import csv

import numpy as np
import pandas as pd
import pytest

from eventflow import compare
from eventflow.config import (fingerprint, load_config, parse_overrides, resolve, variant_config, with_overrides)
from eventflow.experiment import Run, run
from eventflow.models import parameters
from eventflow.paths import CONFIG_DIR
from eventflow.study import load_study, task_count

STUDIES = sorted((CONFIG_DIR / "studies").glob("*.yaml"))
MODEL_CONFIGS = sorted((CONFIG_DIR / "models").rglob("*.yaml"))


def _study_configs(path):
    name, spec, kind = load_study(path)
    if kind is compare:
        return [cfg for _, r in compare.runs(name, spec) for cfg in [r.cfg]]
    if "base" in spec:
        return [variant_config(spec, {})]
    return []


@pytest.mark.parametrize("path", MODEL_CONFIGS, ids=lambda p: p.stem)
def test_every_model_config_names_real_parameters(path):
    cfg = load_config(path)
    assert set(cfg.get("params", {})) <= parameters(cfg["model"])


@pytest.mark.parametrize("path", STUDIES, ids=lambda p: p.stem)
def test_every_study_loads_and_every_variant_names_real_parameters(path):
    assert task_count(path) >= 1
    for cfg in _study_configs(path):
        assert set(cfg.get("params", {})) <= parameters(cfg["model"]), cfg


def test_every_reference_and_blend_names_a_variant():
    for path in STUDIES:
        _, spec, kind = load_study(path)
        if kind is not compare:
            continue
        names = set(spec["variants"])
        assert spec.get("reference", next(iter(names))) in names, path.stem
        assert all(v.get("vs", next(iter(names))) in names for v in spec["variants"].values() if v), path.stem
        assert all(set(w) <= names for w in spec.get("blends", {}).values()), path.stem


def test_overrides_replace_one_value_and_leave_the_base_alone():
    base = {"model": "hgb", "params": {"groups": ["a", "b"], "hgb": {"learning_rate": 0.1}}, "burn_in": 30}
    cfg = with_overrides(base, parse_overrides(["params.hgb.learning_rate=0.05", "burn_in=null", "cleaner.spike_z=.inf"]))
    assert cfg["params"] == {"groups": ["a", "b"], "hgb": {"learning_rate": 0.05}}
    assert cfg["burn_in"] is None and cfg["cleaner"] == {"spike_z": float("inf")}
    assert base["params"]["hgb"]["learning_rate"] == 0.1 and base["burn_in"] == 30


def test_base_configs_are_replaced_key_by_key_and_unknown_keys_fail():
    cfg = resolve({"base": "models/gru.yaml", "burn_in": 30})
    assert cfg["model"] == "gru" and cfg["burn_in"] == 30 and cfg["params"]["hidden"] == 256
    with pytest.raises(ValueError, match="unknown config keys"):
        resolve({"model": "hgb", "burnin": 30})
    with pytest.raises(ValueError, match="has no parameters"):
        resolve({"model": "gru", "params": {"hiden": 64}})
    with pytest.raises(ValueError, match="has no parameters"):
        with_overrides(cfg, {"params.dropuot": 0.1})


def test_variants_do_not_inherit_the_base_description():
    assert "description" not in variant_config({"base": "models/gru.yaml"}, {})


def test_fingerprints_depend_on_settings_not_on_descriptions():
    cfg = load_config(CONFIG_DIR / "models" / "hgb.yaml")
    same = with_overrides(cfg, {"description": "another text", "calibrate": True})
    assert fingerprint(cfg)[0] == fingerprint(same)[0]
    assert fingerprint(cfg)[0] != fingerprint(with_overrides(cfg, {"burn_in": 60}))[0]
    assert fingerprint(cfg)[0] != fingerprint(cfg, sample=100)[0]


def test_a_run_is_logged_once_and_then_reused(isolated_results):
    cfg = load_config(CONFIG_DIR / "models" / "ngram3.yaml")
    first = run(Run("check/ngram3", cfg, sample=120))
    again = run(Run("check/ngram3 under another name", cfg, sample=120))
    assert np.array_equal(first.P, again.P)
    assert len(list(csv.DictReader(open(isolated_results)))) == 1


def test_calibrated_runs_log_a_second_row(isolated_results):
    run(Run("check/calibrated", with_overrides(load_config(CONFIG_DIR / "models" / "prior.yaml"), {"calibrate": True}),
            sample=120))
    rows = list(csv.DictReader(open(isolated_results)))
    assert [r["model"] for r in rows] == ["ngram", "ngram+temperature"]


def test_a_comparison_study_writes_paired_differences(isolated_results, tmp_path):
    spec = {"base": "models/ngram3.yaml", "reference": "order_3",
            "variants": {"order_3": {}, "order_1": {"params.order": 1}, "fresh": {"fold_seed": 2026, "vs": "fresh"}},
            "blends": {"mix": {"order_3": 0.5, "order_1": 0.5}}}
    table = compare.run_study("check", spec, sample=120).set_index("variant")
    assert table.loc["order_3", "diff"] == 0 and table.loc["order_1", "diff"] > 0       # the 3-gram is better
    assert table.loc["fresh", "vs"] == "fresh" and "mix" in table.index
    assert (tmp_path / "studies" / "check_sample120.csv").exists()


def test_variants_on_other_rows_need_their_own_reference(isolated_results):
    spec = {"base": "models/ngram3.yaml", "variants": {"a": {}, "fresh": {"fold_seed": 2026}}}
    with pytest.raises(ValueError, match="different rows"):
        compare.run_study("check", spec, sample=120)


def test_one_task_runs_one_run(isolated_results):
    spec = {"base": "models/ngram3.yaml", "variants": {"a": {}, "b": {"params.order": 1}}}
    assert compare.task_count(spec) == 2
    compare.run_study("check", spec, task=1, sample=120)
    rows = pd.read_csv(isolated_results)
    assert rows.experiment.tolist() == ["check/b"]
