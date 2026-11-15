"""Guards for the Transformer and the shared sequence training (models/sequence_training.py).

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
from eventflow.evaluate import CVSettings, cross_validate, iter_folds  # noqa: E402
from eventflow.models.gru import DEFAULTS as GRU_DEFAULTS, build_net, gru_fit_predict  # noqa: E402
from eventflow.models.sequence_training import TRAINING_DEFAULTS, fit_predict_sequences  # noqa: E402
from eventflow.models.transformer import ARCHITECTURE, build_transformer, transformer_fit_predict  # noqa: E402
from eventflow.sequences import CHANNELS  # noqa: E402

_train = load_train()
SMALL = _train[_train[SEQ_ID].isin(_train[SEQ_ID].drop_duplicates().iloc[:300])].reset_index(drop=True)
TINY = dict(d_model=16, heads=2, layers=2, ff=32, event_dim=8, input_dim=8, static_dim=2, dropout=0.0)


def test_outputs_never_depend_on_later_positions():
    torch.manual_seed(0)
    net = build_transformer(14, len(CHANNELS), [4, 4], **TINY).eval()
    ev, x, st = torch.randint(1, 15, (3, 60)), torch.randn(3, 60, len(CHANNELS)), torch.randint(0, 5, (3, 2))
    cut = 37
    ev2, x2 = ev.clone(), x.clone()
    ev2[:, cut:] = torch.randint(1, 15, (3, 60 - cut))
    x2[:, cut:] = torch.randn(3, 60 - cut, len(CHANNELS)) * 10
    out, out2 = net(ev, x, st), net(ev2, x2, st)
    assert torch.allclose(out[:, :cut], out2[:, :cut], atol=1e-5)
    assert not torch.allclose(out[:, cut:], out2[:, cut:])


def test_training_and_evaluation_modes_compute_the_same_function():
    """Without dropout the two modes must agree (PyTorch's encoder fast path broke this for ALiBi)."""
    torch.manual_seed(0)
    net = build_transformer(14, len(CHANNELS), [4, 4], **TINY)
    ev, x, st = torch.randint(1, 15, (3, 50)), torch.randn(3, 50, len(CHANNELS)), torch.randint(0, 5, (3, 2))
    train_mode = net.train()(ev, x, st)
    with torch.no_grad():
        eval_mode = net.eval()(ev, x, st)
    assert torch.allclose(train_mode, eval_mode, atol=1e-5)


def test_shared_training_reproduces_the_gru_exactly():
    """The Transformer is trained by the same procedure as the GRU, not a look-alike."""
    fold = next(iter_folds(SMALL, CVSettings(n_splits=3)))
    settings = dict(hidden=16, layers=1, max_epochs=2, patience=2, seed=0)
    expected = gru_fit_predict(fold, **settings)
    cfg = {**GRU_DEFAULTS, **settings}
    gru = partial(build_net, **{k: cfg[k] for k in ("hidden", "layers", "event_dim", "input_dim", "static_dim", "dropout")})
    shared = fit_predict_sequences(fold, gru, {k: cfg[k] for k in TRAINING_DEFAULTS}, "gru")
    assert np.allclose(shared, expected)


def test_end_to_end_runs_and_beats_uniform():
    res = cross_validate(partial(transformer_fit_predict, **TINY, max_epochs=3, patience=2),
                         CVSettings(n_splits=3, burn_in=None), train=SMALL)
    assert res.P.shape == (len(res.y), 14) and np.allclose(res.P.sum(1), 1)
    assert res.logloss < np.log(14)


def test_unknown_parameters_fail():
    fold = next(iter_folds(SMALL, CVSettings(n_splits=3)))
    with pytest.raises(ValueError, match="unknown parameters"):
        transformer_fit_predict(fold, d_modle=64)
    assert set(ARCHITECTURE).isdisjoint(TRAINING_DEFAULTS)
