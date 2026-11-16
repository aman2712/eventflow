"""Input ablations of the adopted GRU (DECISIONS.md D18): what each input group is worth.

Run after the configs/gru/drop_*.yaml runs (3 seeds each; make hpc-pull first):
    python -m eventflow.gru_inputs

Each ablation is the adopted tuned GRU (configs/compare/gru_tuned_256x3_e40.yaml) with one input
group removed (models/gru.INPUT_GROUPS). All runs share the same 19,500 validation rows, so the
change against the base is paired: the 3-seed mean's probabilities against the base's 3-seed mean.
A positive change means the model got worse without the group, i.e. the group helps.
Writes results/gru/input_ablation.csv.
"""
import numpy as np
import pandas as pd

from .metrics import log_loss, paired_difference
from .models.gru import INPUT_GROUPS
from .tracking import ROOT

OOF = ROOT / "results" / "oof"
OUT = ROOT / "results" / "gru"
SEEDS = (0, 1, 2)
BASE = "gru_tuned_256x3_e40"


def _seeds(stem):
    runs = [np.load(OOF / f"{stem}__seed{s}.npz") for s in SEEDS]
    return [r["P"] for r in runs], runs[0]["y"], runs[0]["rows"]


def main():
    base_P, y, rows = _seeds(BASE)
    base = np.mean(base_P, axis=0)
    table = [{"without": "(nothing: base)", "logloss": log_loss(base, y), "change": 0.0, "change_se": 0.0,
              "single_seed_mean": np.mean([log_loss(P, y) for P in base_P])}]
    for group in INPUT_GROUPS:
        stem = f"drop_{group}"
        if not all((OOF / f"{stem}__seed{s}.npz").exists() for s in SEEDS):
            print(f"not run yet: {stem}")
            continue
        Ps, y_g, rows_g = _seeds(stem)
        assert (rows_g == rows).all() and (y_g == y).all(), f"{stem}: validation rows differ"
        P = np.mean(Ps, axis=0)
        d, se = paired_difference(P, base, y)
        table.append({"without": group, "logloss": log_loss(P, y), "change": d, "change_se": se,
                      "single_seed_mean": np.mean([log_loss(Q, y) for Q in Ps])})
    table = pd.DataFrame(table).sort_values("change", ascending=False, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "input_ablation.csv", index=False)
    print(f"{len(y)} validation rows; change = Log Loss without the group minus the base (positive: the group helps)")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
