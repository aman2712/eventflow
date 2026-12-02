"""Model configs: what to train and how to validate it, as YAML.

A model config has these keys (only `model` is required):

  model         a name in models.MODELS
  params        keyword arguments of that model function
  scheme, burn_in, max_fit_rows, fold_seed     cv.CVSettings fields
  cleaner       keyword arguments of cleaning.Cleaner
  calibrate     true: also log cross-fitted temperature scaling of the predictions
  description   what the run is, for the run log
  base          the name of another model config this one starts from (e.g. `gru` or
                `earlier/gru_128x2`); every key written here replaces the base's value for that key

Model configs live in configs/models/ and studies in configs/studies/; both are named by their
path inside that folder, without `.yaml` (find_config).

Overrides are {dotted key: value} pairs that replace one value deep inside a config, e.g.
{"params.hgb.learning_rate": 0.05, "burn_in": None}.
"""
import copy
import hashlib
import json
from functools import partial
from pathlib import Path

import yaml

from .cv import CVSettings
from .models import MODELS, parameters
from .paths import CONFIG_DIR

CV_KEYS = ("scheme", "burn_in", "max_fit_rows", "fold_seed")
VARIANT_KEYS = {"base", "vs", "seeds"}  # study variant keys that are not config overrides
KEYS = {"model", "params", "cleaner", "calibrate", "description", "base", *CV_KEYS}


def find_config(name, folder):
    """The file of a config named like `gru` or `earlier/gru_128x2` in configs/<folder>/.

    An existing .yaml path is accepted as it is, so a study or test can point at a file elsewhere.
    """
    if str(name).endswith(".yaml") and Path(name).exists():
        return Path(name)
    path = CONFIG_DIR / folder / f"{name}.yaml"
    if not path.exists():
        raise ValueError(f"no config called {name!r} in configs/{folder}/; choose from: {', '.join(available(folder))}")
    return path


def available(folder):
    """Names of every config in configs/<folder>/."""
    root = CONFIG_DIR / folder
    return sorted(str(p.relative_to(root).with_suffix("")) for p in root.rglob("*.yaml"))


def load_yaml(path):
    path = Path(path)
    return yaml.safe_load(path.read_text()) or {}


def resolve(spec):
    """A complete model config from a mapping that may name a `base` config."""
    spec = dict(spec)
    base = spec.pop("base", None)
    cfg = {**resolve(load_yaml(find_config(base, "models"))), **spec} if base else spec
    unknown = set(cfg) - KEYS
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}; allowed: {sorted(KEYS)}")
    if "model" not in cfg or cfg["model"] not in MODELS:
        raise ValueError(f"config needs `model`, one of {sorted(MODELS)}; got {cfg.get('model')!r}")
    _check_params(cfg)
    return cfg


def _check_params(cfg):
    unknown = set(cfg.get("params", {})) - parameters(cfg["model"])
    if unknown:
        raise ValueError(f"{cfg['model']} has no parameters {sorted(unknown)}; it takes {sorted(parameters(cfg['model']))}")


def load_config(name):
    """A model config by name (`gru`) or by path."""
    return resolve(load_yaml(find_config(name, "models")))


def with_overrides(cfg, overrides):
    """A copy of `cfg` with each {dotted key: value} override applied (checked if `cfg` is a model config)."""
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        *parents, leaf = key.split(".")
        target = cfg
        for parent in parents:
            target = target.setdefault(parent, {})
        target[leaf] = value
    if cfg.get("model") in MODELS:
        _check_params(cfg)
    return cfg


def parse_overrides(pairs):
    """{dotted key: value} from command-line KEY=VALUE strings; values are YAML (e.g. null, [a, b])."""
    overrides = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"expected KEY=VALUE, got {pair!r}")
        overrides[key] = yaml.safe_load(value)
    return overrides


def cv_settings(cfg):
    chosen = {k: cfg[k] for k in CV_KEYS if k in cfg}
    return CVSettings(**chosen, cleaner=tuple(sorted(cfg.get("cleaner", {}).items())))


def model_function(cfg):
    return partial(MODELS[cfg["model"]], **cfg.get("params", {}))


def fingerprint(cfg, sample=None):
    """A short id of everything that decides a run's predictions (not its description or calibration)."""
    settings = cv_settings(cfg)
    decisive = {"model": cfg["model"], "params": cfg.get("params", {}), "scheme": settings.scheme,
                "burn_in": settings.burn_in, "max_fit_rows": settings.max_fit_rows, "n_splits": settings.n_splits,
                "fold_seed": settings.fold_seed, "cleaner": dict(settings.cleaner), "sample": sample}
    return hashlib.sha1(json.dumps(decisive, sort_keys=True, default=str).encode()).hexdigest()[:12], decisive


def variant_config(spec, overrides):
    """The model config of one study variant: the study's base, then its `set`, then the variant's overrides."""
    base = resolve({"base": overrides.get("base", spec["base"])})
    base.pop("description", None)          # describes the base model, not this variant
    cfg = with_overrides(base, spec.get("set", {}))
    return with_overrides(cfg, {k: v for k, v in overrides.items() if k not in VARIANT_KEYS})
