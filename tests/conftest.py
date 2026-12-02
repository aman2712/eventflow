"""Shared test data and isolation. Run from the repo root: python -m pytest

The tests need the EventFlow CSVs in data/raw/. Every test that runs an experiment writes its
predictions and run-log rows to a temporary folder, never to results/.
"""
import pytest

from eventflow.cv import CVSettings, make_cv_folds
from eventflow.data import first_sequences, load_train
from eventflow.features.history import event_vocabulary

TRAIN = load_train()
CLASSES = event_vocabulary(TRAIN)
K = len(CLASSES)


def small(n):
    """The first n training sequences."""
    return first_sequences(TRAIN, n)


def first_fold(n=240, **settings):
    return make_cv_folds(small(n), CVSettings(n_splits=3, **settings))[0]


@pytest.fixture
def isolated_results(tmp_path, monkeypatch):
    """Send predictions, run-log rows and study tables to tmp_path; returns the run log's path."""
    import eventflow.compare
    import eventflow.experiment
    log = tmp_path / "experiments.csv"
    monkeypatch.setattr(eventflow.experiment, "PREDICTIONS_DIR", tmp_path / "oof")
    monkeypatch.setattr(eventflow.compare, "STUDIES_DIR", tmp_path / "studies")
    monkeypatch.setattr(eventflow.experiment, "RUN_LOG", log)
    monkeypatch.setattr(eventflow.experiment, "SAMPLE_RUN_LOG", log)
    eventflow.experiment._FOLDS.clear()
    return log
