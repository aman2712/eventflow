"""Stage 3 final comparison: paired differences between the candidate models (DECISIONS.md D13).

Run after configs/stage3/hgb_*.yaml and the GRU seeds have been trained (make hpc-pull first):
    python -m eventflow.stage3_report

Every model was scored on the same validation rows (same folds, same test_like_plus cut-offs),
so all comparisons are paired. Writes results/stage3/final_comparison.csv.
"""
import numpy as np
import pandas as pd

from .metrics import log_loss, log_loss_se, paired_difference
from .tracking import ROOT

OOF = ROOT / "results" / "oof"
OUT = ROOT / "results" / "stage3"
MODELS = {
    "hgb D8 (current counts recency, D8 settings)": ["hgb_d8_reference"],
    "hgb tuned, full set (10 groups)": ["hgb_tuned_full"],
    "hgb tuned, re-selected (counts recency sensor_change)": ["hgb_tuned_reselected"],
    "gru, burn-in 30 (3-seed mean)": [f"gru_base__seed{s}" for s in range(3)],
    "gru, no burn-in (3-seed mean)": [f"gru_burn_in_none__seed{s}" for s in range(3)],
}
REFERENCE = "hgb D8 (current counts recency, D8 settings)"


def load(names):
    zs = [np.load(OOF / f"{n}.npz") for n in names]
    rows = zs[0]["rows"]
    assert all((z["rows"] == rows).all() for z in zs), f"{names}: validation rows differ"
    return np.mean([z["P"] for z in zs], axis=0), zs[0]["y"], rows


def main():
    loaded = {name: load(files) for name, files in MODELS.items()}
    P_ref, y, rows = loaded[REFERENCE]
    best_hgb = min((n for n in loaded if n.startswith("hgb")), key=lambda n: log_loss(loaded[n][0], y))
    out = []
    for name, (P, y_m, rows_m) in loaded.items():
        assert (rows_m == rows).all() and (y_m == y).all(), f"{name}: not the same validation rows"
        d_ref, se_ref = paired_difference(P, P_ref, y)
        d_best, se_best = paired_difference(P, loaded[best_hgb][0], y)
        out.append({"model": name, "logloss": log_loss(P, y), "se": log_loss_se(P, y),
                    "vs_d8": d_ref, "vs_d8_se": se_ref, "vs_best_hgb": d_best, "vs_best_hgb_se": se_best,
                    "accuracy": float((P.argmax(1) == y).mean())})
    table = pd.DataFrame(out).sort_values("logloss", ignore_index=True)
    table.attrs["best_hgb"] = best_hgb
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "final_comparison.csv", index=False)
    print(f"best gradient-boosting model: {best_hgb}")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
