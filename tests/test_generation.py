"""Guards for the generation study: exact stepwise generation, sound diagnostics, an end-to-end run."""
import numpy as np
import pytest

import eventflow.generation as generation
from eventflow.config import load_yaml
from eventflow.features.sequences import CHANNELS
from eventflow.models.gru import build_gru
from eventflow.paths import CONFIG_DIR

from conftest import K

torch = pytest.importorskip("torch")


def test_feeding_one_event_at_a_time_gives_the_same_logits_as_the_whole_sequence():
    torch.manual_seed(0)
    net = build_gru(K, len(CHANNELS), [4, 4], hidden=16, layers=2, event_dim=8, input_dim=8, static_dim=2,
                    dropout=0.0).eval()
    events, inputs, static = torch.randint(1, K + 1, (3, 40)), torch.zeros(3, 40, len(CHANNELS)), torch.zeros(3, 2).long()
    whole = net(events, inputs, static)
    logits, state = net.forward_with_state(events[:, :25], inputs[:, :25], static)
    steps = [logits]
    for t in range(25, 40):
        logits, state = net.forward_with_state(events[:, t:t + 1], inputs[:, t:t + 1], static, state)
        steps.append(logits)
    assert torch.allclose(torch.cat(steps, 1), whole, atol=1e-5)


def test_divergence_is_zero_for_equal_and_one_for_disjoint_counts():
    assert generation._js({1: 5, 2: 5}, {1: 10, 2: 10}) == pytest.approx(0)
    assert generation._js({1: 5}, {2: 5}) == pytest.approx(1)


def test_diversity_finds_duplicates_and_memorised_windows():
    continuations = np.zeros((2, 3, 12), np.int64)
    continuations[1, 1] = np.arange(12) % K                     # prefix 1 has one continuation unlike the others
    training = generation._windows(np.zeros((1, 12), np.int64), generation.MEMORY_WINDOW)
    out = generation.diversity(continuations, training)
    assert out["duplicate_rate"] == 1.0                           # both prefixes have two identical continuations
    assert 0 < out["in_training_10gram"] < 1


def test_the_study_runs_end_to_end_on_a_sample(isolated_results, tmp_path, monkeypatch):
    monkeypatch.setattr(generation, "GENERATION_DIR", tmp_path / "generation")
    monkeypatch.setattr(generation, "SAMPLE_RUN_LOG", isolated_results)
    spec = load_yaml(CONFIG_DIR / "studies" / "generation.yaml")
    spec["set"] = {**spec["set"], "params.hidden": 16, "params.layers": 1, "params.max_epochs": 2}
    spec["samples"] = 3
    table = generation.run_study("generation", spec, sample=120).set_index("generator")
    assert {"gru", "gru_greedy", "ngram3", "unigram", "real_other_fold"} <= set(table.index)
    assert table.loc["gru_greedy", "distinct_3"] < table.loc["gru", "distinct_3"]   # greedy decoding repeats itself
    assert (tmp_path / "generation" / "sample120" / "examples.csv").exists()
