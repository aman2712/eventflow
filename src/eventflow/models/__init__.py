"""The models. MODELS maps a config's `model` name to its model function for cv.cross_validate."""
import inspect

from .gru import gru_fit_predict
from .hgb import hgb_fit_predict
from .logreg import logreg_fit_predict
from .ngram import ngram_fit_predict
from .transformer import transformer_fit_predict

MODELS = {"ngram": ngram_fit_predict, "hgb": hgb_fit_predict, "logreg": logreg_fit_predict,
          "gru": gru_fit_predict, "transformer": transformer_fit_predict}


def parameters(model):
    """The keyword arguments a model function accepts (the keys a config's `params` may use)."""
    fn = MODELS[model]
    return getattr(fn, "parameters", None) or set(inspect.signature(fn).parameters) - {"fold"}
