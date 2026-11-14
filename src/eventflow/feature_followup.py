"""Stage 3 feature follow-up: tune, re-select, try fold-fitted groups, trim (DECISIONS.md D11).

Run:  python -m eventflow.feature_followup          (about 3-6 h on 32 CPU cores)

Follows up the D8 feature study, whose caveats were that groups were selected at fixed
gradient-boosting settings and at group level only. Same validation (5 folds, test_like_plus,
120,000 fit rows per fold), every comparison a paired difference on identical rows.

  1. tune      a small grid of HGB settings on the D8 selected set and on the full set
  2. reselect  leave-one-group-out and backward elimination (feature_study's own functions)
               with the tuned settings
  3. new       add the fold-fitted groups (fitted_features.py): HMM regimes, stacked 3-gram
  4. trim      inside the kept groups: cap events-since at 50, drop one count window at a time
  5. confirm   final set vs the D8 model on folds drawn with a fresh seed
  6. calibrate cross-fitted temperature scaling of the D8 and final models (calibration.py)

Results go to results/stage3/ and results/experiments.csv (experiments named 'stage3/...').
"""
import json
import time

import numpy as np
import pandas as pd

from .calibration import calibration_report
from .data import load_train
from .evaluate import CVSettings, iter_folds
from .feature_study import FRESH_SEED, SIGNIFICANCE, PreparedFold, backward_elimination, leave_one_out
from .features import GROUPS
from .fitted_features import FITTED_GROUPS
from .metrics import log_loss, log_loss_se, paired_difference
from .models.hgb import HGB_DEFAULTS, build_features, fit_predict_columns, select_columns
from .tracking import ROOT, log_experiment

OUT = ROOT / "results" / "stage3"
CODE = "src/eventflow/feature_followup.py"
SETTINGS = CVSettings(max_fit_rows=120_000)
D8_SELECTED = ["current", "counts", "recency"]
D8_PARAMS = {"max_iter": 300, **HGB_DEFAULTS}

# Grid: the D8 settings, then slower learning with early stopping and varied capacity/regularisation.
CANDIDATES = [D8_PARAMS] + [
    {"max_iter": 1000, "learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": msl,
     "l2_regularization": l2, **({"max_features": mf} if mf else {})}
    for lr, leaves, msl, l2, mf in [
        (0.03, 31, 80, 1.0, None), (0.03, 63, 80, 1.0, None), (0.03, 15, 80, 1.0, None),
        (0.03, 31, 200, 1.0, None), (0.03, 31, 40, 1.0, None), (0.03, 31, 80, 5.0, None),
        (0.03, 63, 200, 5.0, None), (0.03, 15, 200, 5.0, None), (0.1, 31, 80, 1.0, None),
        (0.03, 31, 80, 1.0, 0.5), (0.03, 63, 200, 5.0, 0.5),
    ]]
COUNT_WINDOWS = {"last5": "frac_*_last5", "last20": "frac_*_last20", "last50": "frac_*_last50",
                 "sofar": "frac_*_sofar"}
RECENCY_CAP = 50


class Scorer:
    """Out-of-fold probabilities for (groups, HGB settings, trims), each computed once."""

    def __init__(self, settings, groups):
        self.folds, self.group_of = [], {}
        train = load_train()
        for fold in iter_folds(train, settings):
            t0 = time.time()
            X = build_features(fold, np.r_[fold.fit_rows, fold.val_rows], groups)
            self.group_of = X.attrs["groups"]
            n = len(fold.fit_rows)
            self.folds.append(PreparedFold(X.iloc[:n], X.iloc[n:].reset_index(drop=True), fold.y_fit, fold.y_val,
                                           len(fold.classes)))
            print(f"  prepared fold {fold.index}: {X.shape[1]} features ({time.time() - t0:.0f}s)", flush=True)
        self.y = np.concatenate([f.y_val for f in self.folds])
        self.fold_sizes = [len(f.y_val) for f in self.folds]
        self._cache = {}

    def proba(self, groups, params=D8_PARAMS, drop=(), cap=None):
        key = (frozenset(groups), json.dumps(params, sort_keys=True), tuple(sorted(drop)), cap)
        if key not in self._cache:
            t0 = time.time()
            p = dict(params)
            max_iter = p.pop("max_iter", 300)
            parts = []
            for f in self.folds:
                X_fit, X_val = (f.X_fit.copy(), f.X_val.copy()) if cap else (f.X_fit, f.X_val)
                X_fit.attrs["groups"] = X_val.attrs["groups"] = self.group_of
                cols = select_columns(X_fit, groups, drop, cap)
                select_columns(X_val, groups, drop, cap)
                parts.append(fit_predict_columns(X_fit, f.y_fit, X_val, cols, f.n_classes, max_iter=max_iter, **p))
            self._cache[key] = np.vstack(parts)
            print(f"  scored {sorted(groups)} {p} drop={list(drop)} cap={cap}: "
                  f"{log_loss(self._cache[key], self.y):.4f} ({time.time() - t0:.0f}s)", flush=True)
        return self._cache[key]

    def score(self, groups, **kw):
        P = self.proba(groups, **kw)
        b = np.cumsum([0] + self.fold_sizes)
        per_fold = [log_loss(P[i:j], self.y[i:j]) for i, j in zip(b[:-1], b[1:])]
        return {"logloss": log_loss(P, self.y), "se": log_loss_se(P, self.y), "fold_sd": float(np.std(per_fold, ddof=1))}

    def compare(self, a, b, kw_a=None, kw_b=None):
        return paired_difference(self.proba(a, **(kw_a or {})), self.proba(b, **(kw_b or {})), self.y)

    def fold_index(self):
        return np.repeat(np.arange(len(self.fold_sizes)), self.fold_sizes)

    def view(self, **kw):
        """An object with feature_study's scorer interface, for fixed settings/trims."""
        return _View(self, kw)


class _View:
    def __init__(self, scorer, kw):
        self.s, self.kw, self.group_of, self.y = scorer, kw, scorer.group_of, scorer.y

    def proba(self, groups):
        return self.s.proba(groups, **self.kw)

    def score(self, groups):
        return self.s.score(groups, **self.kw)

    def compare(self, a, b):
        return self.s.compare(a, b, self.kw, self.kw)


def _log(name, groups, scorer, notes, params, drop=(), cap=None, seed=SETTINGS.seed):
    s = scorer.score(groups, params=params, drop=drop, cap=cap)
    desc = " ".join(groups) + (f"; drop {' '.join(drop)}" if drop else "") + (f"; recency cap {cap}" if cap else "")
    log_experiment(f"stage3/{name}", "hgb", desc, SETTINGS.scheme, s["logloss"], len(scorer.y), s["se"], s["fold_sd"],
                   params=json.dumps({"hgb": params, "max_fit_rows": SETTINGS.max_fit_rows, "fold_seed": seed}),
                   code=CODE, notes=notes)
    return s


def tune(scorer, groups):
    rows = []
    for i, params in enumerate(CANDIDATES):
        s = scorer.score(groups, params=params)
        d, se = scorer.compare(groups, groups, {"params": params}, {"params": D8_PARAMS})
        rows.append({"candidate": i, "params": json.dumps(params), **s, "delta_vs_d8": d, "paired_se": se})
    return pd.DataFrame(rows).sort_values("logloss", ignore_index=True)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    full = list(GROUPS)

    print("[1/6] building features (all groups + fold-fitted groups) for every fold", flush=True)
    scorer = Scorer(SETTINGS, full + FITTED_GROUPS)
    _log("d8_reference", D8_SELECTED, scorer, "D8 selected set at D8 settings (reference for Stage 3)", D8_PARAMS)

    print("[2/6] tuning", flush=True)
    tuning = pd.concat([tune(scorer, D8_SELECTED).assign(groups="d8_selected"),
                        tune(scorer, full).assign(groups="full")], ignore_index=True)
    tuning.to_csv(OUT / "tuning.csv", index=False)
    best_sel = tuning[tuning.groups == "d8_selected"].iloc[0]
    best_full = tuning[tuning.groups == "full"].iloc[0]
    tuned = json.loads(best_sel.params if best_sel.logloss <= best_full.logloss else best_full.params)
    for name, g, row in [("tuned_selected", D8_SELECTED, best_sel), ("tuned_full", full, best_full)]:
        _log(name, g, scorer, f"best of {len(CANDIDATES)} settings on this set: delta vs D8 settings "
                              f"{row.delta_vs_d8:+.4f} ± {row.paired_se:.4f}", json.loads(row.params))
    (OUT / "tuned_params.json").write_text(json.dumps(tuned, indent=2))

    print("[3/6] re-selecting groups with the tuned settings", flush=True)
    view = scorer.view(params=tuned)
    loo = leave_one_out(view, full)
    loo.to_csv(OUT / "leave_one_out_tuned.csv", index=False)
    reselected, path = backward_elimination(view, full)
    path.to_csv(OUT / "elimination_path_tuned.csv", index=False)
    _log("reselected", reselected, scorer, f"backward elimination at tuned settings (rule: delta < {SIGNIFICANCE} SE)", tuned)

    print("[4/6] fold-fitted groups on top of the re-selected set", flush=True)
    new_rows = []
    for extra in [["regime"], ["ngram_stack"], ["regime", "ngram_stack"]]:
        d, se = view.compare(reselected + extra, reselected)
        new_rows.append({"added": "+".join(extra), "logloss_with": view.score(reselected + extra)["logloss"],
                         "delta": d, "paired_se": se, "shown_to_help": -d > SIGNIFICANCE * se})
        _log("new_groups", reselected + extra, scorer, f"adds {'+'.join(extra)}: delta {d:+.4f} ± {se:.4f} (paired)", tuned)
    new = pd.DataFrame(new_rows)
    new.to_csv(OUT / "new_groups.csv", index=False)
    helpful = [g for g in FITTED_GROUPS if new.set_index("added").loc[g, "shown_to_help"]]
    best = reselected + helpful

    print("[5/6] trimming inside the kept groups", flush=True)
    trim_rows = []
    trims = [("recency_cap50", (), RECENCY_CAP)] + [(f"drop_counts_{k}", (p,), None) for k, p in COUNT_WINDOWS.items()]
    for name, drop, cap in trims:
        if "counts" not in best and name.startswith("drop_counts"):
            continue
        if "recency" not in best and name == "recency_cap50":
            continue
        d, se = scorer.compare(best, best, {"params": tuned, "drop": drop, "cap": cap}, {"params": tuned})
        trim_rows.append({"trim": name, "drop": drop, "cap": cap, "delta": d, "paired_se": se,
                          "kept": d < SIGNIFICANCE * se,
                          "logloss": scorer.score(best, params=tuned, drop=drop, cap=cap)["logloss"]})
        _log("trim", best, scorer, f"{name}: delta {d:+.4f} ± {se:.4f} (paired)", tuned, drop, cap)
    trim = pd.DataFrame(trim_rows)
    trim.to_csv(OUT / "trims.csv", index=False)
    # Simplify only where it is safe: take every trim not shown to hurt (< 2 SE alone), then keep them
    # only if together they cost less than 1 paired SE, so small individual costs cannot add up.
    drop = tuple(p for r in trim_rows if r["kept"] for p in r["drop"])
    cap = RECENCY_CAP if any(r["cap"] and r["kept"] for r in trim_rows) else None
    if drop or cap:
        d, se = scorer.compare(best, best, {"params": tuned, "drop": drop, "cap": cap}, {"params": tuned})
        _log("trim", best, scorer, f"all kept trims together: delta {d:+.4f} ± {se:.4f} (paired); "
                                   f"{'applied' if d < se else 'rejected (>= 1 SE)'}", tuned, drop, cap)
        if d >= se:
            drop, cap = (), None
    final = {"groups": best, "params": tuned, "drop": list(drop), "recency_cap": cap}
    d, se = scorer.compare(best, D8_SELECTED, {"params": tuned, "drop": drop, "cap": cap}, {"params": D8_PARAMS})
    _log("final", best, scorer, f"Stage 3 model vs D8 model: delta {d:+.4f} ± {se:.4f} (paired)", tuned, drop, cap)
    (OUT / "final_model.json").write_text(json.dumps({**final, "delta_vs_d8": d, "paired_se": se}, indent=2))

    print("[6/6] calibration, then the fresh-seed confirmation", flush=True)
    cal_rows = []
    for name, groups, kw in [("d8", D8_SELECTED, {"params": D8_PARAMS}),
                             ("final", best, {"params": tuned, "drop": drop, "cap": cap})]:
        rep = calibration_report(scorer.proba(groups, **kw), scorer.y, scorer.fold_index())
        cal_rows.append({"model": name, "logloss_raw": rep["logloss_raw"], "logloss_calibrated": rep["logloss_calibrated"],
                         "paired_diff": rep["paired_diff"], "paired_se": rep["paired_se"], "T_all": rep["T_all"],
                         "T_per_fold": json.dumps(rep["temps"])})
        Q = rep["P_calibrated"]
        log_experiment(f"stage3/calibration", "hgb+temperature", f"{name} model", SETTINGS.scheme, rep["logloss_calibrated"],
                       len(scorer.y), log_loss_se(Q, scorer.y), "", params=json.dumps({"T_all": rep["T_all"]}), code=CODE,
                       notes=f"cross-fitted temperature scaling; paired diff vs raw {rep['paired_diff']:+.4f} ± {rep['paired_se']:.4f}")
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration_hgb.csv", index=False)

    fresh = Scorer(CVSettings(max_fit_rows=SETTINGS.max_fit_rows, seed=FRESH_SEED), list(set(best) | set(D8_SELECTED)))
    d, se = fresh.compare(best, D8_SELECTED, {"params": tuned, "drop": drop, "cap": cap}, {"params": D8_PARAMS})
    _log("fresh_final", best, fresh, f"fresh fold seed: final - D8 {d:+.4f} ± {se:.4f}", tuned, drop, cap, seed=FRESH_SEED)
    _log("fresh_d8", D8_SELECTED, fresh, "fresh fold seed: D8 model", D8_PARAMS, seed=FRESH_SEED)
    pd.DataFrame([{"delta_final_minus_d8": d, "paired_se": se, "fold_seed": FRESH_SEED}]).to_csv(OUT / "fresh_check.csv", index=False)

    print(tuning.to_string(), loo.to_string(), path.to_string(), new.to_string(), trim.to_string(),
          json.dumps(final, indent=2), sep="\n\n")
    print(f"done in {(time.time() - t0) / 60:.0f} min -> {OUT}")


if __name__ == "__main__":
    main()
