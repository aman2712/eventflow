"""Comparison studies: variants of a model config, scored on identical validation rows.

A comparison study (configs/studies/*.yaml without a `kind`, or `kind: compare`) has:

  description   what the study asks
  base          the model config every variant starts from (path relative to configs/)
  set           {dotted key: value} overrides applied to every variant (optional)
  seeds         model seeds; each variant runs once per seed and is scored on the mean of its
                seeds' probabilities (optional; without it each variant runs once). A variant can
                give its own `seeds`, e.g. `seeds: [null]` for a tree model in a study of networks
  reference     the variant every other variant is compared with (default: the first)
  variants      {name: {dotted key: value}}; a variant may also give its own `base` config, and
                `vs: <variant>` to be compared with that variant instead of the reference (needed
                when it is validated on other rows, e.g. on a fresh fold seed)
  blends        {name: {variant: weight, ...}}: weighted averages of variants' probabilities

Every difference is paired: Log Loss of the variant minus Log Loss of its reference on the same
rows, with the standard error of the per-row differences. Negative means the variant is better.
The table goes to results/studies/<study>.csv.
"""
import numpy as np
import pandas as pd

from .calibration import calibration_report
from .config import cv_settings, variant_config, with_overrides
from .experiment import Run, run
from .metrics import log_loss, log_loss_se, paired_difference
from .paths import STUDIES_DIR

def runs(study, spec, sample=None):
    """Every run of the study, as (variant, Run), grouped so that runs sharing folds are adjacent."""
    found = []
    for variant, overrides in spec["variants"].items():
        overrides = overrides or {}
        cfg = variant_config(spec, overrides)
        for seed in overrides.get("seeds", spec.get("seeds", [None])):
            seeded = cfg if seed is None else with_overrides(cfg, {"params.seed": seed})
            label = f"{study}/{variant}" + ("" if seed is None else f" (seed {seed})")
            command = f"python -m eventflow study configs/studies/{study}.yaml  # {label}"
            found.append((variant, Run(f"{study}/{variant}", seeded, sample, command)))
    order = {key: i for i, key in enumerate(dict.fromkeys(repr(cv_settings(r.cfg)) for _, r in found))}
    return sorted(found, key=lambda vr: order[repr(cv_settings(vr[1].cfg))])


def run_study(study, spec, task=None, sample=None):
    """Run one task (an index into runs()), or every missing run followed by the comparison table."""
    todo = runs(study, spec, sample)
    if task is not None:
        run(todo[task][1])
        return None
    for _, r in todo:
        run(r)
    table = comparison_table(spec, todo)
    STUDIES_DIR.mkdir(parents=True, exist_ok=True)
    out = STUDIES_DIR / f"{study}{f'_sample{sample}' if sample else ''}.csv"
    table.to_csv(out, index=False)
    print(table.round(4).to_string())
    print(f"-> {out}")
    return table


def task_count(spec):
    return sum(len((v or {}).get("seeds", spec.get("seeds", [None]))) for v in spec["variants"].values())


def comparison_table(spec, todo):
    scored = _seed_means(todo)
    for name, weights in spec.get("blends", {}).items():
        scored[name] = _blend(scored, weights)
    reference = spec.get("reference", next(iter(spec["variants"])))
    rows = []
    for name, s in scored.items():
        vs = (spec["variants"].get(name) or {}).get("vs", reference)          # blends use the reference
        rows.append({"variant": name, "description": s["description"], **_scores(s), **_versus(name, s, vs, scored[vs])})
    return pd.DataFrame(rows)


def _seed_means(todo):
    """{variant: probabilities averaged over its seeds, labels, folds, single-seed scores, settings}."""
    scored = {}
    for variant, r in todo:
        result = run(r)
        s = scored.setdefault(variant, {"P": [], "y": result.y, "rows": result.rows, "fold": result.fold,
                                        "single": [], "description": r.cfg.get("description", ""),
                                        "calibrate": r.cfg.get("calibrate", False)})
        if not np.array_equal(result.rows, s["rows"]):
            raise ValueError(f"{variant}: seeds were validated on different rows")
        s["P"].append(result.P)
        s["single"].append(log_loss(result.P, result.y))
    for s in scored.values():
        s["n_seeds"] = len(s["P"])
        s["P"] = np.mean(s["P"], axis=0)
    return scored


def _blend(scored, weights):
    parts = [scored[v] for v in weights]
    if any(not np.array_equal(p["rows"], parts[0]["rows"]) for p in parts):
        raise ValueError(f"blend {weights}: its variants were validated on different rows")
    P = sum(w * scored[v]["P"] for v, w in weights.items()) / sum(weights.values())
    description = " + ".join(f"{w:g} {v}" for v, w in weights.items())
    return {**parts[0], "P": P, "single": [], "n_seeds": None, "description": description, "calibrate": False}


def _scores(s):
    P, y = s["P"], s["y"]
    out = {"logloss": log_loss(P, y), "se": log_loss_se(P, y), "accuracy": float((P.argmax(1) == y).mean()),
           "n_rows": len(y), "n_seeds": s["n_seeds"]}
    if len(s["single"]) > 1:
        out["single_seed_mean"] = float(np.mean(s["single"]))
        out["single_seed_sd"] = float(np.std(s["single"], ddof=1))
    if s["calibrate"]:
        report = calibration_report(P, y, s["fold"])
        out["temperature_change"], out["temperature_T"] = report["paired_diff"], report["T_all"]
    return out


def _versus(name, s, ref_name, ref):
    if not np.array_equal(s["rows"], ref["rows"]):
        raise ValueError(f"{name} and {ref_name} were validated on different rows; "
                         f"give {name} `vs:` a reference validated on its own rows")
    diff, se = paired_difference(s["P"], ref["P"], s["y"])
    folds = np.unique(s["fold"])
    better = sum(log_loss(s["P"][s["fold"] == f], s["y"][s["fold"] == f]) <
                 log_loss(ref["P"][s["fold"] == f], s["y"][s["fold"] == f]) for f in folds)
    return {"vs": ref_name, "diff": diff, "diff_se": se, "folds_better": f"{better}/{len(folds)}"}
