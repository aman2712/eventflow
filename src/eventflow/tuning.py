"""Hyperparameter tuning studies with Optuna, for any model.

A tuning study (`kind: tuning`) has:

  description, base, set   the model config to tune, as in a comparison study
  search        {dotted key: range}; a range is {low, high} (add `log: true` for a log scale and
                `int: true` for whole numbers) or {choices: [...]}
  first_trial   {dotted key: value}: the setting to try first, normally the current one, so the
                baseline is always part of the study
  trials        trials to finish across all workers; hours: stop each worker after this long
  workers       parallel workers sharing the study (one Slurm array task each)

Every trial is scored exactly as a run of the config: the same folds, cleaning, burn-in and
validation rows, pooled out-of-fold Log Loss. Folds and their inputs are built once per worker,
so a trial only trains the model. A trial reports its pooled loss after each fold, and the median
pruner stops a setting that is clearly worse than earlier trials on the same folds.

The winner is chosen on these folds, so its score is optimistic: confirm it with a comparison
study that also scores it on fresh folds. With `--report`, every trial goes to
results/tuning/<study>_trials.csv and the best setting to results/tuning/<study>_best.json.
"""
import json

import numpy as np
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

from .config import model_function, variant_config, with_overrides
from .cv import fold_predictions
from .experiment import folds_for
from .metrics import nll
from .paths import TUNING_DIR
from .splits import SEED

RANDOM_TRIALS_FIRST = 10     # random trials before the TPE sampler starts modelling the search space
PRUNE_AFTER_FOLDS = 2        # a trial is never pruned on its first fold alone


def run_study(study, spec, task=None, sample=None, report=False):
    if report:
        return write_report(study)
    worker = task or 0
    cfg = variant_config(spec, {})
    folds = folds_for(cfg, sample)
    optuna_study = open_study(study, worker)
    if "first_trial" in spec:
        optuna_study.enqueue_trial(spec["first_trial"], skip_if_exists=True)
    finished = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    optuna_study.optimize(lambda trial: objective(trial, spec["search"], cfg, folds),
                          timeout=spec.get("hours", 22) * 3600, gc_after_trial=True,
                          callbacks=[optuna.study.MaxTrialsCallback(spec["trials"], states=finished)])


def task_count(spec):
    return spec.get("workers", 1)


def suggest(trial, search):
    """{dotted key: value} for one trial."""
    chosen = {}
    for key, space in search.items():
        if "choices" in space:
            chosen[key] = trial.suggest_categorical(key, space["choices"])
        elif space.get("int"):
            chosen[key] = trial.suggest_int(key, space["low"], space["high"], log=space.get("log", False))
        else:
            chosen[key] = trial.suggest_float(key, space["low"], space["high"], log=space.get("log", False))
    return chosen


def objective(trial, search, cfg, folds):
    """Pooled out-of-fold Log Loss of one setting."""
    fit_predict = model_function(with_overrides(cfg, suggest(trial, search)))
    losses = []
    for k, (fold, P) in enumerate(fold_predictions(fit_predict, folds)):
        losses.append(nll(P, fold.y_val))
        trial.report(float(np.concatenate(losses).mean()), k)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return float(np.concatenate(losses).mean())


def open_study(name, worker=0):
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    path = str(TUNING_DIR / f"{name}.journal")
    storage = JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
    sampler = optuna.samplers.TPESampler(seed=SEED + worker, n_startup_trials=RANDOM_TRIALS_FIRST, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=RANDOM_TRIALS_FIRST, n_warmup_steps=PRUNE_AFTER_FOLDS - 1)
    return optuna.create_study(study_name=name, storage=storage, sampler=sampler, pruner=pruner,
                               direction="minimize", load_if_exists=True)


def write_report(name):
    study = open_study(name)
    trials = study.trials_dataframe(attrs=("number", "value", "state", "params", "duration"))
    trials.to_csv(TUNING_DIR / f"{name}_trials.csv", index=False)
    best = study.best_trial
    (TUNING_DIR / f"{name}_best.json").write_text(json.dumps(best.params) + "\n")
    print(f"{len(trials)} trials {trials.state.value_counts().to_dict()}; best #{best.number}: {best.value:.4f} {best.params}")
