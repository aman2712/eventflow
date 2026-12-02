"""Guards for the deep sequence models and their shared training: causal outputs, consistent modes, valid runs."""
import numpy as np
import pytest

from eventflow.cv import CVSettings, cross_validate, make_cv_folds
from eventflow.features.sequences import CHANNELS
from eventflow.models.gru import build_gru, gru_fit_predict
from eventflow.models.sequence_training import TRAINING_DEFAULTS
from eventflow.models.transformer import ARCHITECTURE, build_transformer, transformer_fit_predict

from conftest import K, small

torch = pytest.importorskip("torch")
FOLDS = make_cv_folds(small(300), CVSettings(n_splits=3, burn_in=None))
TINY_GRU = dict(hidden=16, layers=2, event_dim=8, input_dim=8, static_dim=2, dropout=0.0)
TINY_TRANSFORMER = dict(d_model=16, heads=2, layers=2, ff=32, event_dim=8, input_dim=8, static_dim=2, dropout=0.0)
QUICK = dict(max_epochs=2, patience=2)


def _batch(T=60):
    return torch.randint(1, K + 1, (3, T)), torch.randn(3, T, len(CHANNELS)), torch.randint(0, 5, (3, 2))


@pytest.mark.parametrize("net", [lambda: build_gru(K, len(CHANNELS), [4, 4], **TINY_GRU),
                                 lambda: build_transformer(K, len(CHANNELS), [4, 4], **TINY_TRANSFORMER)],
                         ids=["gru", "transformer"])
def test_outputs_never_depend_on_later_positions(net):
    torch.manual_seed(0)
    net = net().eval()
    ev, x, st = _batch()
    cut = 37
    ev2, x2 = ev.clone(), x.clone()
    ev2[:, cut:] = torch.randint(1, K + 1, (3, 60 - cut))
    x2[:, cut:] = torch.randn(3, 60 - cut, len(CHANNELS)) * 10
    out, out2 = net(ev, x, st), net(ev2, x2, st)
    assert torch.allclose(out[:, :cut], out2[:, :cut], atol=1e-5)
    assert not torch.allclose(out[:, cut:], out2[:, cut:])


def test_transformer_training_and_evaluation_modes_compute_the_same_function():
    """Without dropout the two modes must agree (PyTorch's encoder fast path broke this for ALiBi)."""
    torch.manual_seed(0)
    net = build_transformer(K, len(CHANNELS), [4, 4], **TINY_TRANSFORMER)
    ev, x, st = _batch(50)
    train_mode = net.train()(ev, x, st)
    with torch.no_grad():
        eval_mode = net.eval()(ev, x, st)
    assert torch.allclose(train_mode, eval_mode, atol=1e-5)


@pytest.mark.parametrize("fit_predict, params", [(gru_fit_predict, TINY_GRU), (transformer_fit_predict, TINY_TRANSFORMER)],
                         ids=["gru", "transformer"])
def test_end_to_end_runs_and_beats_uniform(fit_predict, params):
    result = cross_validate(lambda fold: fit_predict(fold, **params, **QUICK), FOLDS)
    assert result.P.shape == (len(result.y), K) and np.allclose(result.P.sum(1), 1)
    assert result.logloss < np.log(K)


def test_dropping_inputs_changes_the_model_but_not_the_cached_encoding():
    fold = FOLDS[0]
    base = gru_fit_predict(fold, **TINY_GRU, **QUICK)
    cached = fold.cache["sequences"][1].inputs.copy()
    slim = gru_fit_predict(fold, **TINY_GRU, **QUICK, drop=["timing", "static"])
    assert np.array_equal(fold.cache["sequences"][1].inputs, cached)
    assert not np.allclose(base, slim)
    assert np.allclose(gru_fit_predict(fold, **TINY_GRU, **QUICK), base)       # same seed, same model


def test_unknown_parameters_fail():
    with pytest.raises(ValueError, match="unknown parameters"):
        transformer_fit_predict(FOLDS[0], d_modle=64)
    assert set(ARCHITECTURE).isdisjoint(TRAINING_DEFAULTS)
