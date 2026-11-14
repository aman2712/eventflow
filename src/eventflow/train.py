"""Cross-validate one model config, log the run and keep its out-of-fold predictions.

    python -m eventflow.train --config configs/<name>.yaml

Config keys:
  experiment, model (a models.REGISTRY name), features, notes   what the run is, for the log
  params                                                        arguments of the model's fit_predict
  scheme, burn_in, max_fit_rows                                  evaluate.CVSettings fields
  cleaner                                                       arguments of cleaning.Cleaner
"""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import yaml

from .cleaning import Cleaner
from .evaluate import CVSettings, cross_validate
from .models import REGISTRY
from .tracking import ROOT, log_experiment

OOF_DIR = ROOT / "results" / "oof"
SETTINGS_KEYS = ("scheme", "burn_in", "max_fit_rows")


def settings_from(cfg):
    chosen = {k: cfg[k] for k in SETTINGS_KEYS if k in cfg}
    return CVSettings(**chosen, make_cleaner=partial(Cleaner, **cfg.get("cleaner", {})))


def run(config_path):
    config_path = Path(config_path)
    cfg = yaml.safe_load(config_path.read_text())
    settings = settings_from(cfg)
    params = cfg.get("params", {})
    res = cross_validate(partial(REGISTRY[cfg["model"]], **params), settings)
    logged = {"params": params, "burn_in": settings.burn_in, "max_fit_rows": settings.max_fit_rows,
              "cleaner": cfg.get("cleaner", {})}
    run_id = log_experiment(cfg["experiment"], cfg["model"], cfg.get("features", ""), settings.scheme,
                            res.logloss, len(res.y), res.se, res.fold_sd, params=json.dumps(logged),
                            code=str(config_path), notes=cfg.get("notes", ""))
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OOF_DIR / f"{config_path.stem}.npz", P=res.P, y=res.y, rows=res.rows, fold=res.fold)
    print(f"run {run_id}: {cfg['experiment']} / {cfg['model']}  log loss {res.logloss:.4f} ± {res.se:.4f}"
          f"  (fold sd {res.fold_sd:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    run(parser.parse_args().config)
