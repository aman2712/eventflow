"""Cross-validate one model config, log the run and keep its out-of-fold predictions.

    python -m eventflow.train --config configs/<name>.yaml [--set KEY=VALUE ...] [--name NAME] [--seed N]

--set changes one config value for this run (dotted keys reach inside, values are YAML), so
one base config can serve a family of controlled variants, e.g.
    --set params.groups=[current,counts] --set burn_in=60 --name hgb_no_lags
--name names the run's out-of-fold file (default: the config's file name).
--seed sets the model's seed (params.seed); the folds and validation rows never change.

Config keys:
  experiment, model (a models.REGISTRY name), features, notes   what the run is, for the log
  params                                                        arguments of the model's fit_predict
  scheme, burn_in, max_fit_rows                                  evaluate.CVSettings fields
  fold_seed                                                     evaluate.CVSettings.seed: draws the folds and
                                                                validation rows (a fresh split, D16)
  cleaner                                                       arguments of cleaning.Cleaner
  calibrate                                                     true: also log a cross-fitted temperature-scaled
                                                                run (calibration.py, DECISIONS.md D11)
"""
import argparse
import copy
import json
from functools import partial
from pathlib import Path

import numpy as np
import yaml

from .calibration import calibration_report
from .cleaning import Cleaner
from .evaluate import CVSettings, cross_validate
from .metrics import log_loss, log_loss_se
from .models import REGISTRY
from .tracking import ROOT, log_experiment

OOF_DIR = ROOT / "results" / "oof"
SETTINGS_KEYS = {"scheme": "scheme", "burn_in": "burn_in", "max_fit_rows": "max_fit_rows", "fold_seed": "seed"}


def settings_from(cfg):
    chosen = {field: cfg[key] for key, field in SETTINGS_KEYS.items() if key in cfg}
    return CVSettings(**chosen, make_cleaner=partial(Cleaner, **cfg.get("cleaner", {})))


def apply_overrides(cfg, overrides):
    """Return a copy of `cfg` with each "dotted.key=yaml value" override applied."""
    cfg = copy.deepcopy(cfg)
    for override in overrides:
        key, _, value = override.partition("=")
        *parents, leaf = key.split(".")
        target = cfg
        for parent in parents:
            target = target.setdefault(parent, {})
        target[leaf] = yaml.safe_load(value)
    return cfg


def run(config_path, overrides=(), name=None, seed=None):
    config_path = Path(config_path)
    cfg = apply_overrides(yaml.safe_load(config_path.read_text()), overrides)
    tag = name or config_path.stem
    if seed is not None:                       # model seed only; folds and validation rows never change
        cfg["params"] = {**cfg.get("params", {}), "seed": seed}
        tag = f"{tag}__seed{seed}"
    settings = settings_from(cfg)
    params = cfg.get("params", {})
    res = cross_validate(partial(REGISTRY[cfg["model"]], **params), settings)
    logged = {"params": params, "burn_in": settings.burn_in, "max_fit_rows": settings.max_fit_rows,
              "fold_seed": settings.seed, "cleaner": cfg.get("cleaner", {})}
    run_id = log_experiment(cfg["experiment"], cfg["model"], cfg.get("features", ""), settings.scheme,
                            res.logloss, len(res.y), res.se, res.fold_sd, params=json.dumps(logged),
                            code=" ".join([str(config_path), *(f"--set {o}" for o in overrides)]),
                            notes=cfg.get("notes", ""))
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OOF_DIR / f"{tag}.npz", P=res.P, y=res.y, rows=res.rows, fold=res.fold)
    print(f"run {run_id}: {cfg['experiment']} / {cfg['model']}  log loss {res.logloss:.4f} ± {res.se:.4f}"
          f"  (fold sd {res.fold_sd:.4f})")
    if cfg.get("calibrate"):
        calibrate_and_log(cfg, config_path, settings, res, logged, tag)


def calibrate_and_log(cfg, config_path, settings, res, logged, tag):
    """Log a second row for the same predictions after cross-fitted temperature scaling."""
    rep = calibration_report(res.P, res.y, res.fold)
    Q, fold = rep["P_calibrated"], res.fold
    fold_scores = np.array([log_loss(Q[fold == f], res.y[fold == f]) for f in np.unique(fold)])
    temps = ", ".join(f"{t:.3f}" for t in rep["temps"].values())
    notes = (f"cross-fitted temperature scaling of the run above; T per fold {temps}; T on all OOF "
             f"{rep['T_all']:.3f}; paired diff vs raw {rep['paired_diff']:+.4f} ± {rep['paired_se']:.4f}")
    run_id = log_experiment(cfg["experiment"], f"{cfg['model']}+temperature", cfg.get("features", ""),
                            settings.scheme, rep["logloss_calibrated"], len(res.y), log_loss_se(Q, res.y),
                            fold_scores.std(ddof=1), params=json.dumps({**logged, "T_all": rep["T_all"]}),
                            code=str(config_path), notes=notes)
    np.savez_compressed(OOF_DIR / f"{tag}__temperature.npz", P=Q, y=res.y, rows=res.rows, fold=fold)
    print(f"run {run_id}: + temperature  log loss {rep['logloss_calibrated']:.4f}  "
          f"(paired {rep['paired_diff']:+.4f} ± {rep['paired_se']:.4f}, T≈{rep['T_all']:.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one config value")
    parser.add_argument("--name", help="name of the out-of-fold file (default: config file name)")
    parser.add_argument("--seed", type=int, default=None, help="model seed (overrides params.seed)")
    args = parser.parse_args()
    run(args.config, args.set, args.name, args.seed)
