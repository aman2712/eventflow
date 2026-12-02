"""Feature-group selection studies: which groups of history features earn their place?

A selection study (`kind: selection`) scores the classical model with different sets of feature
groups (features/history.py) and answers three questions:

1. Contribution: how much worse does the model get when each group is left out of the full set?
2. Add-back: do the groups in `add_back` (e.g. the columns cleaning drops) help on top of it?
3. Selection: backward elimination. Repeatedly remove the group whose removal hurts least, as long
   as that damage is under `significance` paired standard errors (the group is not shown to help).
   A greedy search on one split can fit that split's noise, so the selected set is compared with
   the full set again on folds drawn with `fresh_fold_seed`.

Keys: description, base (model config), set (overrides), groups (the full set, in order),
add_back, significance, fresh_fold_seed. Every candidate is an ordinary run (experiment.run): it
is logged once, and the folds' feature groups are built once and reused by every candidate.
Tables go to results/studies/<study>/.
"""
import pandas as pd

from .config import variant_config, with_overrides
from .experiment import Run, run
from .metrics import paired_difference
from .paths import STUDIES_DIR

SIGNIFICANCE = 2.0


class GroupScorer:
    """Out-of-fold predictions of the study's model for any set of feature groups."""

    def __init__(self, study, spec, sample=None, fold_seed=None):
        self.study, self.sample = study, sample
        self.cfg = variant_config(spec, {} if fold_seed is None else {"fold_seed": fold_seed})
        self.tag = "" if fold_seed is None else f"fresh_{fold_seed}/"

    def result(self, groups):
        cfg = with_overrides(self.cfg, {"params.groups": list(groups)})
        name = f"{self.study}/{self.tag}{'+'.join(groups)}"
        return run(Run(name, cfg, self.sample, f"python -m eventflow study configs/studies/{self.study}.yaml"))

    def logloss(self, groups):
        return self.result(groups).logloss

    def compare(self, a, b):
        """(mean, paired SE) of Log Loss with groups `a` minus with groups `b`; positive means `a` is worse."""
        ra, rb = self.result(a), self.result(b)
        return paired_difference(ra.P, rb.P, ra.y)


def run_study(study, spec, task=None, sample=None):
    groups, significance = list(spec["groups"]), spec.get("significance", SIGNIFICANCE)
    scorer = GroupScorer(study, spec, sample)
    out = STUDIES_DIR / f"{study}{f'_sample{sample}' if sample else ''}"
    out.mkdir(parents=True, exist_ok=True)

    contribution = leave_one_out(scorer, groups, significance)
    added = pd.DataFrame([add_back(scorer, groups, extra, significance) for extra in spec.get("add_back", [])])
    selected, path = backward_elimination(scorer, groups, significance)
    tables = {"leave_one_out": contribution, "add_back": added, "elimination_path": path}
    if "fresh_fold_seed" in spec:
        tables["fresh_check"] = fresh_check(study, spec, sample, selected, groups)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(4).to_string()}")
    print(f"\nselected groups: {selected} -> {out}")
    return selected


def task_count(spec):
    return 1


def leave_one_out(scorer, groups, significance=SIGNIFICANCE):
    rows = []
    for group in groups:
        without = [g for g in groups if g != group]
        delta, se = scorer.compare(without, groups)
        rows.append({"group": group, "logloss_without": scorer.logloss(without), "delta": delta, "paired_se": se,
                     "shown_to_help": delta > significance * se})
    return pd.DataFrame(rows).sort_values("delta", ascending=False, ignore_index=True)


def add_back(scorer, groups, extra, significance=SIGNIFICANCE):
    delta, se = scorer.compare(groups + [extra], groups)
    return {"group": extra, "logloss_with": scorer.logloss(groups + [extra]), "delta": delta, "paired_se": se,
            "shown_to_help": -delta > significance * se}


def backward_elimination(scorer, groups, significance=SIGNIFICANCE):
    """(selected groups, one row per round)."""
    current, path = list(groups), []
    while len(current) > 1:
        weakest = leave_one_out(scorer, current, significance).iloc[-1]
        removed = weakest.delta < significance * weakest.paired_se
        if removed:
            current.remove(weakest.group)
        path.append({"round": len(path) + 1, "weakest_group": weakest.group, "delta": weakest.delta,
                     "paired_se": weakest.paired_se, "removed": removed, "groups_after": " ".join(current),
                     "logloss_after": scorer.logloss(current)})
        if not removed:
            break
    return current, pd.DataFrame(path)


def fresh_check(study, spec, sample, selected, full):
    fresh = GroupScorer(study, spec, sample, fold_seed=spec["fresh_fold_seed"])
    delta, se = fresh.compare(selected, full)
    rows = [{"set": name, "groups": " ".join(g), "logloss": fresh.logloss(g)}
            for name, g in [("selected", selected), ("full", full)]]
    return pd.DataFrame(rows).assign(delta_selected_minus_full=delta, paired_se=se,
                                     fold_seed=spec["fresh_fold_seed"])
