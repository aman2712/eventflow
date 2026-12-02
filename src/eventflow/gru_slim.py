"""Is the slimmer GRU better than the adopted one? (DECISIONS.md D19)

Run after the configs/gru/{slim,fresh_*}.yaml runs (3 seeds each; make hpc-pull first):
    python -m eventflow.gru_slim

Two GRU variants against the adopted tuned GRU, each as a 3-seed mean, paired on identical rows:
  * without static codes (the best single input ablation),
  * slim: without static codes, sensor z-scores, missing/spike counts and position.
Both were chosen after seeing the ablations on the project's folds (fold seed 2210), so a win
there is optimistic. They are also re-scored on fresh folds (fold seed 2026), where nothing was
chosen; a variant replaces the adopted GRU only if it wins there too.
Writes results/gru/slim_comparison.csv.
"""
import numpy as np
import pandas as pd

from .metrics import log_loss, paired_difference
from .tracking import ROOT

OOF = ROOT / "results" / "oof"
OUT = ROOT / "results" / "gru"
SEEDS = (0, 1, 2)
FOLDS = {  # fold set: (base, {variant label: out-of-fold stem})
    "project folds (seed 2210)": ("gru_tuned_256x3_e40", {"without static codes": "drop_static", "slim": "slim"}),
    "fresh folds (seed 2026)": ("fresh_base", {"without static codes": "fresh_drop_static", "slim": "fresh_slim"}),
}


def _mean(stem):
    """3-seed mean probabilities, labels and rows, or None if a seed is missing."""
    paths = [OOF / f"{stem}__seed{s}.npz" for s in SEEDS]
    if not all(p.exists() for p in paths):
        return None
    runs = [np.load(p) for p in paths]
    return np.mean([r["P"] for r in runs], axis=0), runs[0]["y"], runs[0]["rows"], [log_loss(r["P"], r["y"]) for r in runs]


def main():
    table = []
    for folds, (base_stem, variants) in FOLDS.items():
        base = _mean(base_stem)
        if base is None:
            print(f"{folds}: base {base_stem} not run yet")
            continue
        Pb, y, rows, single = base
        table.append({"folds": folds, "model": "adopted GRU (base)", "logloss": log_loss(Pb, y),
                      "single_seed_mean": np.mean(single), "vs_base": 0.0, "vs_base_se": 0.0, "rows": len(y)})
        for label, stem in variants.items():
            v = _mean(stem)
            if v is None:
                print(f"{folds}: {stem} not run yet")
                continue
            P, y_v, rows_v, single = v
            assert (rows_v == rows).all() and (y_v == y).all(), f"{stem}: validation rows differ from {base_stem}"
            d, se = paired_difference(P, Pb, y)
            table.append({"folds": folds, "model": label, "logloss": log_loss(P, y), "single_seed_mean": np.mean(single),
                          "vs_base": d, "vs_base_se": se, "rows": len(y)})
    if not table:
        return
    table = pd.DataFrame(table)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "slim_comparison.csv", index=False)
    print("vs_base: Log Loss minus the adopted GRU's on the same rows (negative: the variant is better)")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
