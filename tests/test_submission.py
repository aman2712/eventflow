"""Guards for the final predictions: train only on training sequences, one prediction per test prefix, labels read last."""
import numpy as np
import pandas as pd
import pytest
import yaml

import eventflow.submission as submission
from eventflow import compare
from eventflow.cv import CVSettings, make_final_fold
from eventflow.data import SEQ_ID, first_sequences, load_test

from conftest import K, small

STUDY = {"base": "models/ngram3.yaml", "variants": {"trigram": {}, "transitions": {"params.order": 1}}}


def test_the_final_fold_trains_on_training_sequences_and_predicts_each_test_prefix_once():
    train, (test, _) = small(150), load_test()
    test = first_sequences(test, 30)
    fold = make_final_fold(train, test, CVSettings(burn_in=None))
    seq = fold.clean[SEQ_ID].to_numpy()
    assert set(seq[fold.fit_rows]) <= set(train[SEQ_ID]) and fold.in_train[fold.fit_rows].all()
    assert sorted(seq[fold.val_rows]) == sorted(test[SEQ_ID].unique())                 # one row per prefix
    last_index = test.groupby(SEQ_ID)["event_index"].max()
    assert (fold.pos[fold.val_rows] == last_index.reindex(seq[fold.val_rows]).to_numpy()).all()   # its last event
    assert (fold.y_val == -1).all()                                                     # answers are unknown here
    with pytest.raises(ValueError, match="overlap"):
        make_final_fold(train, train)


def test_a_submission_runs_end_to_end_on_a_sample(isolated_results, tmp_path, monkeypatch):
    path = tmp_path / "tiny_study.yaml"
    path.write_text(yaml.safe_dump(STUDY))
    monkeypatch.setattr(submission, "SUBMISSION_DIR", tmp_path / "predictions")
    monkeypatch.setattr(submission, "PREDICTIONS_DIR", tmp_path / "oof")
    monkeypatch.setattr(submission, "SAMPLE_RUN_LOG", isolated_results)
    spec = {"study": str(path), "blend": ["trigram", "transitions"]}
    with pytest.raises(RuntimeError, match="have not been done"):
        submission.run_study("final", spec, sample=120)                    # the weight needs saved predictions
    compare.run_study("tiny_study", STUDY, sample=120)
    scores = submission.run_study("final", spec, sample=120).set_index("model")
    written = pd.read_csv(tmp_path / "predictions" / "sample120" / "test_probabilities.csv")
    assert written.shape[1] == K + 1 and np.allclose(written.drop(columns=SEQ_ID).sum(1), 1)
    assert {"blend", "trigram", "transitions"} <= set(scores.index)
    weight = pd.read_csv(tmp_path / "predictions" / "sample120" / "blend_weight.csv").iloc[-1]
    assert 0 <= weight["weight_chosen_on_other_folds"] <= 1
