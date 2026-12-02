"""Guards for the error analysis: it never trains, and its tables add up."""
import numpy as np
import pytest
import yaml

import eventflow.error_analysis as error_analysis
from eventflow import compare

STUDY = {"base": "models/ngram3.yaml", "variants": {"trigram": {}, "transitions": {"params.order": 1}}}


@pytest.fixture
def study_file(tmp_path):
    path = tmp_path / "tiny_study.yaml"
    path.write_text(yaml.safe_dump(STUDY))
    return path


def test_it_refuses_to_run_before_the_runs_exist(isolated_results, study_file, tmp_path, monkeypatch):
    monkeypatch.setattr(error_analysis, "ERROR_ANALYSIS_DIR", tmp_path / "errors")
    with pytest.raises(RuntimeError, match="have not been done yet"):
        error_analysis.run_study("errors", {"study": str(study_file), "model": "trigram"}, sample=120)
    assert not list(tmp_path.rglob("*.npz"))                          # nothing was trained


def test_tables_add_up(isolated_results, study_file, tmp_path, monkeypatch):
    monkeypatch.setattr(error_analysis, "ERROR_ANALYSIS_DIR", tmp_path / "errors")
    compare.run_study("tiny_study", STUDY, sample=120)
    spec = {"study": str(study_file), "model": "trigram", "compare_with": "transitions"}
    tables = error_analysis.run_study("errors", spec, sample=120)
    summary, per_class = tables["summary"].iloc[0], tables["per_class"]
    assert per_class["share"].sum() == pytest.approx(1) and per_class["share_of_loss"].sum() == pytest.approx(1)
    assert summary["logloss"] < summary["compare_logloss"]            # the 3-gram beats the transition table
    calibration = tables["calibration"]
    assert calibration["rows"].sum() == summary["rows"] and 0 <= summary["ece"] < 1
    for factor, part in tables["by_context"].groupby("factor"):
        assert part["rows"].sum() == summary["rows"], factor
    assert tables["hardest"]["loss"].is_monotonic_decreasing
    assert set(tables["by_context"].query("factor == 'cutoff'")["value"]) == {"test_like", "random"}
    assert np.isfinite(tables["per_class"]["diff_vs_other"]).all()
