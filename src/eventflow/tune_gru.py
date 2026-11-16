"""Tune the GRU's size and regularisation with Optuna (the GRU counterpart of tune.py).

    python -m eventflow.tune_gru --config configs/compare/gru_no_burn_in.yaml --worker 0 --trials 80 --hours 22
    python -m eventflow.tune_gru --config configs/compare/gru_no_burn_in.yaml --report
    python -m eventflow.tune_gru --config configs/compare/gru_no_burn_in.yaml --sequences 300 --trials 2 \
        --study gru_smoke --set params.max_epochs=2          (quick local check on 300 sequences)

Every trial is scored exactly as train.py scores the config: the same five folds, train-fitted
cleaning, no burn-in (D12) and the same 19,500 validation rows, pooled out-of-fold Log Loss.
The folds are cleaned once per worker; each trial only trains the network.

* The search covers SEARCH (network size, dropout, optimiser settings, batch size). Its first
  trial is the current GRU (models/gru.DEFAULTS plus the config's params), so the setting every
  comparison so far used is always part of the study.
* Every trial trains with model seed 0. One GRU's score moves by about 0.002 between seeds
  (configs/compare/, three seeds), so trials closer than that are not really different; the
  winner is re-scored with three seeds by train.py before it replaces the current setting.
* Pruning, the shared journal in results/tuning/ and --report work as in tune.py.
"""
import argparse
from pathlib import Path

import numpy as np
import optuna
import yaml

from .data import SEQ_ID, load_train
from .evaluate import iter_folds
from .metrics import nll
from .models.gru import DEFAULTS, gru_fit_predict
from .train import apply_overrides, settings_from
from .tune import open_study, report

SEARCH = ("hidden", "layers", "dropout", "lr", "weight_decay", "event_dim", "input_dim", "batch_size")


def suggest(trial):
    """The search space: one value for each name in SEARCH, passed to gru_fit_predict."""
    return {
        "hidden": trial.suggest_categorical("hidden", [64, 96, 128, 192, 256]),
        "layers": trial.suggest_int("layers", 1, 3),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 3e-4, 6e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
        "event_dim": trial.suggest_categorical("event_dim", [16, 32, 64]),
        "input_dim": trial.suggest_categorical("input_dim", [32, 64, 128]),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
    }


def prepare_folds(cfg, sequences=None):
    """Cleaned folds for the config's validation settings, built once per worker."""
    train = load_train()
    if sequences:
        keep = train[SEQ_ID].drop_duplicates().iloc[:sequences]
        train = train[train[SEQ_ID].isin(keep)].reset_index(drop=True)
    folds = list(iter_folds(train, settings_from(cfg)))
    print(f"prepared {len(folds)} folds, {sum(len(f.val_rows) for f in folds)} validation rows", flush=True)
    return folds


def objective(trial, folds, fixed):
    """Pooled out-of-fold Log Loss of one GRU setting (model seed 0)."""
    settings = suggest(trial)
    losses = []
    for k, fold in enumerate(folds):
        P = gru_fit_predict(fold, **{**fixed, **settings, "seed": 0})
        losses.append(nll(P, fold.y_val))
        trial.report(float(np.concatenate(losses).mean()), k)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return float(np.concatenate(losses).mean())


def search(cfg, name, worker, trials, hours, sequences=None):
    fixed = {k: v for k, v in cfg.get("params", {}).items() if k not in SEARCH}
    current = {k: cfg.get("params", {}).get(k, DEFAULTS[k]) for k in SEARCH}
    study = open_study(name, worker)
    study.enqueue_trial(current, skip_if_exists=True)
    folds = prepare_folds(cfg, sequences)
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    study.optimize(lambda trial: objective(trial, folds, fixed), timeout=hours * 3600,
                   callbacks=[optuna.study.MaxTrialsCallback(trials, states=finished)], gc_after_trial=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one config value")
    parser.add_argument("--study", help="study name (default: tune_<config file name>)")
    parser.add_argument("--worker", type=int, default=0, help="worker number, seeds this worker's sampler")
    parser.add_argument("--trials", type=int, default=80, help="total trials across all workers")
    parser.add_argument("--hours", type=float, default=22.0, help="stop this worker after this long")
    parser.add_argument("--sequences", type=int, help="use only the first N sequences (quick checks)")
    parser.add_argument("--report", action="store_true", help="write the trial table and best settings, then exit")
    args = parser.parse_args()
    study_name = args.study or f"tune_{Path(args.config).stem}"
    if args.report:
        report(study_name)
    else:
        cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
        search(cfg, study_name, args.worker, args.trials, args.hours, args.sequences)
