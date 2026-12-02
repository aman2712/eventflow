"""Side-by-side comparison of the baselines and the GRU on identical validation rows.

Run after the configs/compare/ runs (make hpc-pull first):
    python -m eventflow.compare_models

Every model in configs/compare/ uses the same cleaning, folds and validation rows (test_like_plus,
fold seed 2210, all training rows), so every difference below is paired. A multi-seed GRU is shown
per seed (the mean and spread of its single-model scores) and as the average of its seeds'
probabilities. Models whose out-of-fold file is missing are listed and skipped.
Writes results/compare/model_comparison.csv.
"""
import numpy as np
import pandas as pd

from .metrics import log_loss, log_loss_se, paired_difference
from .tracking import ROOT

OOF = ROOT / "results" / "oof"
OUT = ROOT / "results" / "compare"
SEEDS = (0, 1, 2)
MODELS = [  # (label, family, out-of-fold file stems)
    ("Training prior", "baseline", ["prior"]),
    ("Transition table (current event)", "baseline", ["transition_table"]),
    ("3-gram", "baseline", ["ngram3"]),
    ("Logistic regression, 8 groups (C=0.01)", "baseline", ["logreg"]),
    ("Gradient boosting, 8 groups (Stage 2)", "baseline", ["hgb_stage2"]),
    ("Gradient boosting, 8 groups (D16 tuned)", "baseline", ["hgb_tuned"]),
    ("GRU, burn-in 30 (3-seed mean)", "gru", [f"gru_burn_in_30__seed{s}" for s in SEEDS]),
    ("GRU, no burn-in (3-seed mean)", "gru", [f"gru_no_burn_in__seed{s}" for s in SEEDS]),
    ("GRU tuned 256x3, 40 epochs (3-seed mean)", "gru", [f"gru_tuned_256x3_e40__seed{s}" for s in SEEDS]),
    ("GRU tuned 256x3 (3-seed mean)", "gru", [f"gru_tuned_256x3__seed{s}" for s in SEEDS]),
    ("GRU tuned 384x3 (3-seed mean)", "gru", [f"gru_tuned_384x3__seed{s}" for s in SEEDS]),
    ("GRU tuned 512x3 (3-seed mean)", "gru", [f"gru_tuned_512x3__seed{s}" for s in SEEDS]),
    ("GRU tuned 256x4 (3-seed mean)", "gru", [f"gru_tuned_256x4__seed{s}" for s in SEEDS]),
]


def _load(stem):
    z = np.load(OOF / f"{stem}.npz")
    return z["P"], z["y"], z["rows"]


def main():
    available = [(label, fam, stems) for label, fam, stems in MODELS if all((OOF / f"{s}.npz").exists() for s in stems)]
    missing = [label for label, _, stems in MODELS if (label, _, stems) not in available]
    if missing:
        print("not run yet (skipped):", "; ".join(missing))
    if not available:
        print(f"no out-of-fold files in {OOF} yet: run configs/compare/ and make hpc-pull first")
        return
    loaded, single = {}, {}
    y = rows = None
    for label, _, stems in available:
        runs = [_load(s) for s in stems]
        for P, y_s, rows_s in runs:
            if rows is None:
                y, rows = y_s, rows_s
            assert (rows_s == rows).all() and (y_s == y).all(), f"{label}: validation rows differ"
        loaded[label] = np.mean([P for P, _, _ in runs], axis=0)
        single[label] = [log_loss(P, y) for P, _, _ in runs]

    trees = [l for l in loaded if l.startswith("Gradient boosting")]
    ref = min(trees, key=lambda l: log_loss(loaded[l], y)) if trees else None
    table = []
    for label, family, stems in available:
        P = loaded[label]
        row = {"model": label, "family": family, "logloss": log_loss(P, y), "se": log_loss_se(P, y),
               "accuracy": float((P.argmax(1) == y).mean()), "n_seeds": len(stems)}
        if len(stems) > 1:
            row["single_seed_mean"] = float(np.mean(single[label]))
            row["single_seed_sd"] = float(np.std(single[label], ddof=1))
        if ref:
            row["vs_best_trees"], row["vs_best_trees_se"] = paired_difference(P, loaded[ref], y)
        table.append(row)
    table = pd.DataFrame(table).sort_values("logloss", ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "model_comparison.csv", index=False)
    print(f"{len(y)} validation rows; paired reference: {ref}")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
