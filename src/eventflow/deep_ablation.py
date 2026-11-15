"""Deep-model cleaning ablations: paired comparisons across seeds (DECISIONS.md D12).

Run after the GRU jobs (make hpc-stage3, then make hpc-pull):
    python -m eventflow.deep_ablation

Reads results/oof/<config>__seed<s>.npz for the base GRU and each ablation. Folds and validation
rows are fixed, so every comparison is a paired difference on identical rows. Training a network
is itself noisy, so each ablation is reported two ways:
  per seed   LL(ablation, seed s) - LL(base, seed s), then the mean and spread over seeds
  ensemble   the same difference for the average of the seeds' probabilities (less training noise)
An effect counts only if it is larger than both the paired SE and the seed-to-seed spread.
Writes results/stage3/deep_cleaning_ablation.csv and logs one ensemble row per config.
"""
import json

import numpy as np
import pandas as pd

from .metrics import log_loss, log_loss_se, paired_difference
from .tracking import ROOT, log_experiment

OOF = ROOT / "results" / "oof"
OUT = ROOT / "results" / "stage3"
BASE = "gru_base"
ABLATIONS = {"gru_burn_in_none": "D2: no burn-in (train on targets from event 1)",
             "gru_burn_in_60": "D2: burn-in at 60",
             "gru_no_spike_handling": "D4: spikes kept"}
SEEDS = (0, 1, 2)


def load(config, seed):
    z = np.load(OOF / f"{config}__seed{seed}.npz")
    return z["P"], z["y"], z["rows"], z["fold"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = {s: load(BASE, s) for s in SEEDS}
    y, rows = base[0][1], base[0][2]
    base_ens = np.mean([base[s][0] for s in SEEDS], axis=0)
    out = [{"config": BASE, "what": "reference: burn-in 30, spikes set to missing",
            **{f"ll_seed{s}": log_loss(base[s][0], y) for s in SEEDS},
            "ll_ensemble": log_loss(base_ens, y)}]
    for config, what in ABLATIONS.items():
        runs = {s: load(config, s) for s in SEEDS}
        assert all((runs[s][2] == rows).all() for s in SEEDS), f"{config}: validation rows differ"
        per_seed = [paired_difference(runs[s][0], base[s][0], y) for s in SEEDS]
        diffs = np.array([d for d, _ in per_seed])
        ens = np.mean([runs[s][0] for s in SEEDS], axis=0)
        d_ens, se_ens = paired_difference(ens, base_ens, y)
        noise = max(se_ens, diffs.std(ddof=1))
        out.append({"config": config, "what": what,
                    **{f"ll_seed{s}": log_loss(runs[s][0], y) for s in SEEDS},
                    "ll_ensemble": log_loss(ens, y),
                    "diff_mean_over_seeds": diffs.mean(), "diff_sd_over_seeds": diffs.std(ddof=1),
                    "paired_se_per_seed": float(np.mean([se for _, se in per_seed])),
                    "diff_ensemble": d_ens, "paired_se_ensemble": se_ens,
                    "verdict": ("worse" if d_ens > 2 * noise else "better" if d_ens < -2 * noise else "within noise")})
    table = pd.DataFrame(out)
    table.to_csv(OUT / "deep_cleaning_ablation.csv", index=False)

    fold = base[0][3]
    for r in table.itertuples():
        P = base_ens if r.config == BASE else np.mean([load(r.config, s)[0] for s in SEEDS], axis=0)
        per_fold = [log_loss(P[fold == f], y[fold == f]) for f in np.unique(fold)]
        note = r.what if r.config == BASE else (f"{r.what}; ensemble diff vs base {r.diff_ensemble:+.4f} ± "
                                                f"{r.paired_se_ensemble:.4f}, per-seed {r.diff_mean_over_seeds:+.4f} "
                                                f"(sd {r.diff_sd_over_seeds:.4f}); {r.verdict}")
        log_experiment("stage3/deep_cleaning_ensemble", "gru (3-seed mean)", r.config, "test_like_plus",
                       log_loss(P, y), len(y), log_loss_se(P, y), float(np.std(per_fold, ddof=1)),
                       params=json.dumps({"seeds": list(SEEDS)}), code="src/eventflow/deep_ablation.py", notes=note)
    print(table.to_string())


if __name__ == "__main__":
    main()
