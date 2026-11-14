"""Feature-group study: which groups of history features earn their place? (DECISIONS.md, D8)

Run:  python -m eventflow.feature_study

The classical model (models/hgb.py) is scored on the project's validation procedure
(evaluate.py) with different sets of feature groups (features.py). Features are built once per
fold; each candidate set only refits the model. The study answers three questions:

1. Contribution. How much worse does the model get when each group is left out of the full set?
2. Add-back. Do the columns the audit dropped (telemetry_ch_1..4, operator_group, shift_code)
   help when they are added back?
3. Selection. Backward elimination: repeatedly remove the group whose removal hurts least, as
   long as that damage is under SIGNIFICANCE paired standard errors (the group is not shown to
   help). Greedy search on one split can fit that split's noise, so the selected set is then
   compared with the full set again on folds drawn with a fresh seed.

Every comparison is a paired difference on identical validation rows. Results go to
results/features/ and to results/experiments.csv (experiments named 'features/...').
"""
import time
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd

from .cleaning import Cleaner
from .data import load_train
from .evaluate import CVSettings, iter_folds
from .features import AUDIT_DROPPED, GROUPS, build_history_features
from .metrics import log_loss, log_loss_se, paired_difference
from .models.hgb import fit_predict_columns
from .tracking import ROOT, log_experiment

OUT = ROOT / "results" / "features"
CODE = "src/eventflow/feature_study.py"
SIGNIFICANCE = 2.0           # a group is "shown to help" if removing it costs more than 2 paired SEs
FRESH_SEED = 2026
SETTINGS = CVSettings(max_fit_rows=120_000, make_cleaner=partial(Cleaner, drop_noise=False))


@dataclass
class PreparedFold:
    X_fit: pd.DataFrame
    X_val: pd.DataFrame
    y_fit: np.ndarray
    y_val: np.ndarray
    n_classes: int


class GroupScorer:
    """Out-of-fold probabilities for any set of feature groups, each set computed once."""

    def __init__(self, settings):
        self.folds, self.group_of = self._prepare(settings)
        self.y = np.concatenate([f.y_val for f in self.folds])
        self.fold_sizes = [len(f.y_val) for f in self.folds]
        self._cache = {}

    @staticmethod
    def _prepare(settings):
        folds, group_of = [], {}
        for fold in iter_folds(load_train(), settings):
            X = build_history_features(fold.clean, fold.classes, np.r_[fold.fit_rows, fold.val_rows])
            group_of = X.attrs["groups"]
            n = len(fold.fit_rows)
            folds.append(PreparedFold(X.iloc[:n], X.iloc[n:], fold.y_fit, fold.y_val, len(fold.classes)))
            print(f"  prepared fold {fold.index}: {X.shape[1]} features")
        return folds, group_of

    def proba(self, groups):
        key = frozenset(groups)
        if key not in self._cache:
            t0 = time.time()
            cols = [c for c, g in self.group_of.items() if g in key]
            self._cache[key] = np.vstack([fit_predict_columns(f.X_fit, f.y_fit, f.X_val, cols, f.n_classes)
                                          for f in self.folds])
            print(f"  scored {sorted(key)}: {log_loss(self._cache[key], self.y):.4f} ({time.time() - t0:.0f}s)")
        return self._cache[key]

    def score(self, groups):
        P = self.proba(groups)
        bounds = np.cumsum([0] + self.fold_sizes)
        per_fold = [log_loss(P[a:b], self.y[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
        return {"logloss": log_loss(P, self.y), "se": log_loss_se(P, self.y), "fold_sd": float(np.std(per_fold, ddof=1))}

    def compare(self, groups_a, groups_b):
        """(mean, paired SE) of LL(a) - LL(b); positive means a is worse."""
        return paired_difference(self.proba(groups_a), self.proba(groups_b), self.y)


def leave_one_out(scorer, groups):
    rows = []
    for group in groups:
        without = [g for g in groups if g != group]
        delta, se = scorer.compare(without, groups)
        rows.append({"group": group, "n_columns": sum(g == group for g in scorer.group_of.values()),
                     "logloss_without": scorer.score(without)["logloss"], "delta": delta, "paired_se": se,
                     "shown_to_help": delta > SIGNIFICANCE * se})
    return pd.DataFrame(rows).sort_values("delta", ascending=False, ignore_index=True)


def add_back(scorer, groups, extra):
    delta, se = scorer.compare(groups + [extra], groups)
    return pd.DataFrame([{"group": extra, "logloss_with": scorer.score(groups + [extra])["logloss"],
                          "delta": delta, "paired_se": se, "shown_to_help": -delta > SIGNIFICANCE * se}])


def backward_elimination(scorer, groups):
    """Return (selected groups, one row per round)."""
    current, path = list(groups), []
    while len(current) > 1:
        weakest = leave_one_out(scorer, current).iloc[-1]
        removed = weakest.delta < SIGNIFICANCE * weakest.paired_se
        if removed:
            current.remove(weakest.group)
        path.append({"round": len(path) + 1, "weakest_group": weakest.group, "delta": weakest.delta,
                     "paired_se": weakest.paired_se, "removed": removed, "groups_after": " ".join(current),
                     "logloss_after": scorer.score(current)["logloss"]})
        if not removed:
            break
    return current, pd.DataFrame(path)


def fresh_split_check(selected, full):
    scorer = GroupScorer(CVSettings(max_fit_rows=SETTINGS.max_fit_rows, seed=FRESH_SEED))
    delta, se = scorer.compare(selected, full)
    rows = [{"set": name, **scorer.score(groups)} for name, groups in [("selected", selected), ("full", full)]]
    return pd.DataFrame(rows).assign(delta_selected_minus_full=delta, paired_se=se), scorer


def log(name, groups, scorer, notes, seed=SETTINGS.seed):
    s = scorer.score(groups)
    log_experiment(f"features/{name}", "hgb", " ".join(groups), SETTINGS.scheme, s["logloss"], len(scorer.y),
                   s["se"], s["fold_sd"], params=f"max_fit_rows={SETTINGS.max_fit_rows}; fold seed {seed}",
                   code=CODE, notes=notes)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("[1/4] building features for every fold")
    scorer = GroupScorer(SETTINGS)
    full = list(GROUPS)
    log("full", full, scorer, "all default groups")

    print("[2/4] leave one group out")
    contribution = leave_one_out(scorer, full)
    contribution.to_csv(OUT / "leave_one_out.csv", index=False)
    for r in contribution.itertuples():
        log("leave_one_out", [g for g in full if g != r.group], scorer,
            f"without {r.group}: delta {r.delta:+.4f} ± {r.paired_se:.4f} (paired)")

    print("[3/4] add back the audit-dropped columns, then backward elimination")
    added = add_back(scorer, full, AUDIT_DROPPED)
    added.to_csv(OUT / "add_back.csv", index=False)
    log("add_back", full + [AUDIT_DROPPED], scorer,
        f"with {AUDIT_DROPPED}: delta {added.delta[0]:+.4f} ± {added.paired_se[0]:.4f} (paired)")
    selected, path = backward_elimination(scorer, full)
    path.to_csv(OUT / "elimination_path.csv", index=False)
    log("selected", selected, scorer, f"backward elimination, removal rule delta < {SIGNIFICANCE} paired SE")

    print("[4/4] selected vs full on a fresh fold seed")
    check, fresh = fresh_split_check(selected, full)
    check.to_csv(OUT / "fresh_split_check.csv", index=False)
    for name, groups in [("fresh_selected", selected), ("fresh_full", full)]:
        log(name, groups, fresh, f"fresh-seed confirmation; selected - full {check.delta_selected_minus_full[0]:+.4f}"
                                 f" ± {check.paired_se[0]:.4f}", seed=FRESH_SEED)

    print(contribution.to_string(), added.to_string(), path.to_string(), check.to_string(), sep="\n\n")
    print(f"selected groups: {selected}\ndone in {(time.time() - t0) / 60:.0f} min -> {OUT}")


if __name__ == "__main__":
    main()
