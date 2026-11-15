"""Model implementations. REGISTRY maps a config's `model` name to its fit_predict function."""
from .gru import gru_fit_predict
from .hgb import hgb_fit_predict
from .logreg import logreg_fit_predict
from .ngram import ngram_fit_predict
from .transformer import transformer_fit_predict

REGISTRY = {"ngram": ngram_fit_predict, "hgb": hgb_fit_predict, "logreg": logreg_fit_predict,
            "gru": gru_fit_predict, "transformer": transformer_fit_predict}
