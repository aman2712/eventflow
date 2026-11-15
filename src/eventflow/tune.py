"""Tune the classical model's hyperparameters with Optuna (DECISIONS.md D16).

    python -m eventflow.tune --config configs/hgb_stage2.yaml --worker 0 --trials 60 --hours 22
    python -m eventflow.tune --config configs/hgb_stage2.yaml --report

--set overrides config values as in train.py (e.g. --set max_fit_rows=20000 for a quick check).

Every trial is scored on the project's validation procedure, exactly as train.py scores a config:
the same five folds, train-fitted cleaning, burn-in and validation rows, pooled out-of-fold Log
Loss. Features are built once per worker; each trial only refits the model.

* The search covers the five settings in STAGE2_SETTINGS (models/hgb.HGB_DEFAULTS plus the share
  of features per split). Its first trial is their Stage 2 values, so the baseline is always part
  of the study.
* After each fold a trial reports its pooled Log Loss so far, and the median pruner stops a
  setting that is clearly worse than earlier trials on the same folds.
* Workers (e.g. a Slurm array) share one study through a journal file in results/tuning/; the
  search stops once `--trials` trials have finished or been pruned, across all workers.

--report writes every trial to results/tuning/<study>_trials.csv and the best settings to
results/tuning/<study>_best.json. The best score here is chosen on these folds, so it is
optimistic; slurm/confirm_tuning.sh re-scores the winner with train.py, including on fresh folds.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from .data import load_train
from .evaluate import iter_folds
from .metrics import nll, to_full_proba
from .models.hgb import HGB_DEFAULTS, history_matrix, make_hgb
from .splits import SEED
from .train import apply_overrides, settings_from
from .tracking import ROOT

OUT = ROOT / "results" / "tuning"
STARTUP_TRIALS = 10          # random trials before the TPE sampler starts modelling the search space
PRUNE_AFTER_FOLDS = 2        # a trial is never pruned on its first fold alone
STAGE2_SETTINGS = {**HGB_DEFAULTS, "max_features": 1.0}     # what every Stage 2 run used


def suggest(trial):
    """The search space: one value for each of STAGE2_SETTINGS, passed to the model as `hgb`."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 255, log=True),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 2000, log=True),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 30.0, log=True),
        "max_features": trial.suggest_float("max_features", 0.2, 1.0),
    }


@dataclass
class PreparedFold:
    X_fit: pd.DataFrame
    y_fit: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    n_classes: int


def prepare_folds(cfg, train=None):
    """Feature matrices of every fold for the config's feature groups, built once."""
    params = cfg.get("params", {})
    groups = {k: params[k] for k in ("groups", "without", "fitted", "drop", "recency_cap") if k in params}
    folds = []
    for fold in iter_folds(load_train() if train is None else train, settings_from(cfg)):
        X, cols = history_matrix(fold, **groups)
        n = len(fold.fit_rows)
        folds.append(PreparedFold(X.iloc[:n][cols], fold.y_fit, X.iloc[n:][cols], fold.y_val, len(fold.classes)))
        print(f"prepared fold {fold.index}: {n} training rows, {len(cols)} features", flush=True)
    return folds


def objective(trial, folds, max_iter):
    """Pooled out-of-fold Log Loss of one hyperparameter setting."""
    settings = suggest(trial)
    losses, trees = [], []
    for k, f in enumerate(folds):
        model = make_hgb(list(f.X_fit.columns), max_iter=max_iter, **settings).fit(f.X_fit, f.y_fit)
        P = to_full_proba(model.predict_proba(f.X_val), model.classes_, f.n_classes)
        losses.append(nll(P, f.y_val))
        trees.append(int(model.n_iter_))
        trial.set_user_attr("trees_per_fold", trees)            # a fold that hits max_iter wanted more trees
        trial.report(float(np.concatenate(losses).mean()), k)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return float(np.concatenate(losses).mean())


def open_study(name, worker=0):
    OUT.mkdir(parents=True, exist_ok=True)
    path = str(OUT / f"{name}.journal")
    storage = JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
    sampler = optuna.samplers.TPESampler(seed=SEED + worker, n_startup_trials=STARTUP_TRIALS, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=STARTUP_TRIALS, n_warmup_steps=PRUNE_AFTER_FOLDS - 1)
    return optuna.create_study(study_name=name, storage=storage, sampler=sampler, pruner=pruner,
                               direction="minimize", load_if_exists=True)


def search(cfg, name, worker, trials, hours):
    study = open_study(name, worker)
    study.enqueue_trial(STAGE2_SETTINGS, skip_if_exists=True)
    folds = prepare_folds(cfg)
    max_iter = cfg.get("params", {}).get("max_iter", 300)
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    study.optimize(lambda trial: objective(trial, folds, max_iter), timeout=hours * 3600,
                   callbacks=[optuna.study.MaxTrialsCallback(trials, states=finished)], gc_after_trial=True)


def report(name):
    study = open_study(name)
    trials = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "duration"))
    trials.to_csv(OUT / f"{name}_trials.csv", index=False)
    best = study.best_trial
    (OUT / f"{name}_best.json").write_text(json.dumps(best.params) + "\n")
    counts = trials.state.value_counts().to_dict()
    print(f"{len(trials)} trials {counts}; best #{best.number}: {best.value:.4f} {best.params}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one config value")
    parser.add_argument("--study", help="study name (default: the config file name)")
    parser.add_argument("--worker", type=int, default=0, help="worker number, seeds this worker's sampler")
    parser.add_argument("--trials", type=int, default=60, help="total trials across all workers")
    parser.add_argument("--hours", type=float, default=22.0, help="stop this worker after this long")
    parser.add_argument("--report", action="store_true", help="write the trial table and best settings, then exit")
    args = parser.parse_args()
    study_name = args.study or Path(args.config).stem
    if args.report:
        report(study_name)
    else:
        cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
        search(cfg, study_name, args.worker, args.trials, args.hours)
