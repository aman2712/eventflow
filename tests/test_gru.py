"""Guards for the GRU sequence model: causal outputs and a valid end-to-end run.

Run from the repo root with:  python -m pytest tests -q
"""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.data import SEQ_ID, load_train  # noqa: E402
from eventflow.evaluate import CVSettings, cross_validate  # noqa: E402
from eventflow.models.gru import build_net, gru_fit_predict  # noqa: E402
from eventflow.sequences import CHANNELS  # noqa: E402


def test_outputs_never_depend_on_later_positions():
    torch.manual_seed(0)
    net = build_net(14, len(CHANNELS), [4, 4], hidden=16, layers=2, event_dim=8, input_dim=8,
                    static_dim=2, dropout=0.0).eval()
    ev = torch.randint(1, 15, (3, 60))
    x = torch.randn(3, 60, len(CHANNELS))
    st = torch.randint(0, 5, (3, 2))
    out = net(ev, x, st)
    cut = 37
    ev2, x2 = ev.clone(), x.clone()
    ev2[:, cut:] = torch.randint(1, 15, (3, 60 - cut))
    x2[:, cut:] = torch.randn(3, 60 - cut, len(CHANNELS)) * 10
    out2 = net(ev2, x2, st)
    assert torch.allclose(out[:, :cut], out2[:, :cut], atol=1e-6)
    assert not torch.allclose(out[:, cut:], out2[:, cut:])


def test_end_to_end_runs_and_beats_uniform():
    train = load_train()
    small = train[train[SEQ_ID].isin(train[SEQ_ID].drop_duplicates().iloc[:300])].reset_index(drop=True)
    res = cross_validate(partial(gru_fit_predict, hidden=32, max_epochs=3, patience=2, seed=0),
                         CVSettings(n_splits=3), train=small)
    assert res.P.shape == (len(res.y), 14) and np.allclose(res.P.sum(1), 1)
    assert res.logloss < np.log(14)
