"""Running one model config: cross-validate it, log it, keep its out-of-fold predictions.

Predictions are saved as results/oof/<fingerprint>.npz, where the fingerprint covers everything
that decides them (config.fingerprint). A config that was already run is loaded instead of
retrained, whichever study asks for it, so studies that share a model share its runs.
Runs on a sample of the data (quick checks) are logged to results/experiments_sample.csv instead.
"""
import json
from dataclasses import dataclass
from functools import cache

import numpy as np

from .calibration import calibration_report
from .config import cv_settings, fingerprint, model_function
from .cv import CVResult, cross_validate, make_cv_folds
from .data import first_sequences, load_train
from .metrics import log_loss, log_loss_se
from .paths import PREDICTIONS_DIR, RUN_LOG, SAMPLE_RUN_LOG
from .tracking import log_experiment


@dataclass
class Run:
    name: str
    cfg: dict
    sample: int | None = None      # use only the first `sample` sequences (quick checks)
    command: str = ""

    @property
    def path(self):
        return PREDICTIONS_DIR / f"{fingerprint(self.cfg, self.sample)[0]}.npz"

    @property
    def done(self):
        return self.path.exists()


def run(r):
    """The run's CVResult: loaded if it was run before, otherwise computed, saved and logged."""
    if r.done:
        saved = np.load(r.path)
        return CVResult(saved["P"], saved["y"], saved["rows"], saved["fold"])
    result = cross_validate(model_function(r.cfg), folds_for(r.cfg, r.sample))
    _save(r, result)
    run_id = _log(r, result)
    print(f"run {run_id}: {r.name}  log loss {result.logloss:.4f} ± {result.se:.4f}  (fold sd {result.fold_sd:.4f})")
    if r.cfg.get("calibrate"):
        _log_temperature_scaling(r, result)
    return result


_FOLDS = {}


def folds_for(cfg, sample=None):
    """The validation folds for a config's settings, shared by consecutive runs with the same settings.

    One set of folds holds five cleaned copies of the data plus their cached features, so only the
    most recent set is kept; studies order their runs so that runs with the same settings follow
    each other.
    """
    key = (cv_settings(cfg), sample)
    if key not in _FOLDS:
        _FOLDS.clear()
        _FOLDS[key] = make_cv_folds(training_data(sample), key[0])
    return _FOLDS[key]


@cache
def training_data(sample=None):
    """The training table, or its first `sample` sequences; loaded once per process."""
    train = load_train()
    return first_sequences(train, sample) if sample else train


def _save(r, result):
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    _, decisive = fingerprint(r.cfg, r.sample)
    np.savez_compressed(r.path, P=result.P, y=result.y, rows=result.rows, fold=result.fold,
                        config=json.dumps(decisive, default=str))


def _log(r, result, model_suffix="", P=None, notes=""):
    P = result.P if P is None else P
    fold_scores = [log_loss(P[result.fold == f], result.y[result.fold == f]) for f in np.unique(result.fold)]
    fp, decisive = fingerprint(r.cfg, r.sample)
    return log_experiment(r.name, r.cfg["model"] + model_suffix, r.cfg.get("description", ""),
                          cv_settings(r.cfg).scheme, log_loss(P, result.y), len(result.y), log_loss_se(P, result.y),
                          float(np.std(fold_scores, ddof=1)), params=json.dumps(decisive, default=str),
                          code=r.command, notes=(notes + "; " if notes else "") + f"predictions {fp}",
                          log_path=RUN_LOG if r.sample is None else SAMPLE_RUN_LOG)


def _log_temperature_scaling(r, result):
    report = calibration_report(result.P, result.y, result.fold)
    temps = ", ".join(f"{t:.3f}" for t in report["temps"].values())
    notes = (f"cross-fitted temperature scaling of the run above; T per fold {temps}; T on all predictions "
             f"{report['T_all']:.3f}; paired diff vs raw {report['paired_diff']:+.4f} ± {report['paired_se']:.4f}")
    run_id = _log(r, result, "+temperature", report["P_calibrated"], notes)
    print(f"run {run_id}: + temperature  log loss {report['logloss_calibrated']:.4f}  "
          f"(paired {report['paired_diff']:+.4f} ± {report['paired_se']:.4f}, T≈{report['T_all']:.3f})")
