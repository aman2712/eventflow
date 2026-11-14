"""Validation-design study: which local validation scheme should model selection use?

Run:  python -m eventflow.validation_study            (about 15-20 minutes on a laptop CPU)

The brief requires model development and selection on splits built from TRAINING data, with
the test labels kept for final evaluation only. So this study never loads
eventflow_test_labels.csv. It compares four schemes (splits.SCHEMES) with three label-free checks:

1. Adversarial validation. For each scheme, can a classifier tell its prediction points apart
   from the 900 real test prediction points (last observed row of each test prefix), using
   inputs only? AUC near 0.5 means "looks like the test"; AUC near 1 means "obviously different".
   Run with all features, and again without explicitly positional features.
2. Prefix-length match. KS test between each scheme's prefix lengths and the test prefix lengths.
3. Scores, noise and model ranking. Six models (n-gram orders 1-4, HistGradientBoosting on the
   current row, HistGradientBoosting on full history features) are trained on the training folds of
   a 5-fold sequence split and scored under every scheme on the held-out folds. We report the
   pooled Log Loss and its standard error, the fold-to-fold spread, and whether each scheme ranks
   the models the same way as the test-like scheme.

Outputs go to results/validation_design/ and one row per (model, scheme) and per adversarial
check is appended to results/experiments.csv.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .cleaning import Cleaner
from .data import EVENT, IDX, SEQ_ID, load_test, load_train
from .features import CATEGORICAL, GROUPS, build_history_features, columns_for, event_vocabulary
from .metrics import log_loss, log_loss_se, paired_difference, to_full_proba
from .models.ngram import NGramModel, context_matrix
from .splits import BURN_IN, SCHEMES, make_folds, prediction_rows
from .tracking import ROOT, log_experiment

OUT = ROOT / "results" / "validation_design"
SEED = 2210
N_FIT = 120_000                # training rows per fold for the boosted models
MAX_ALL_TRANSITIONS = 60_000   # cap on scored rows for the all_transitions scheme (random subset)
CODE = "src/eventflow/validation_study.py"


def hgb(cols, seed=SEED, max_iter=300):
    return HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=80, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=seed,
        categorical_features=[c in CATEGORICAL for c in cols])


def kendall(a, b):
    return float(stats.kendalltau(a, b).statistic)


def adversarial(train_clean, test_clean, classes, rng):
    """Label-free check: AUC of telling each scheme's prediction points from the test prediction points."""
    test_rows = np.flatnonzero(np.r_[test_clean[SEQ_ID].to_numpy()[1:] != test_clean[SEQ_ID].to_numpy()[:-1], True])
    X_te = build_history_features(test_clean, classes, test_rows)
    all_ids = set(train_clean[SEQ_ID].unique())
    positional = [c for c in X_te.columns if c in ("position", "elapsed") or c.endswith("_sofar")]
    test_len = test_clean.groupby(SEQ_ID).size().to_numpy()
    rows_out, ks_out = [], []
    for scheme in SCHEMES:
        r = prediction_rows(train_clean, all_ids, scheme, seed=SEED)
        if len(r) > 20_000:
            r = np.sort(rng.choice(r, 20_000, replace=False))
        X_tr = build_history_features(train_clean, classes, r)
        plen = train_clean[IDX].to_numpy()[r] + 1
        ks = stats.ks_2samp(plen, test_len)
        ks_out.append({"scheme": scheme, "n_points": len(r), "prefix_len_min": int(plen.min()), "prefix_len_max": int(plen.max()),
                       "prefix_len_mean": float(plen.mean()), "ks_stat_vs_test": float(ks.statistic), "ks_p_vs_test": float(ks.pvalue)})
        for view, drop in [("all features", []), ("without positional features", positional)]:
            cols = [c for c in X_te.columns if c not in drop]
            aucs = []
            for rep in range(3):
                # balanced sample: as many scheme points as test points
                pick = rng.choice(len(X_tr), size=min(len(X_tr), len(X_te)), replace=False)
                X = pd.concat([X_tr.iloc[pick][cols], X_te[cols]], ignore_index=True)
                yy = np.r_[np.zeros(len(pick)), np.ones(len(X_te))]
                oof = np.zeros(len(X))
                for tr_i, va_i in StratifiedKFold(5, shuffle=True, random_state=SEED + rep).split(X, yy):
                    m = hgb(cols, seed=SEED + rep, max_iter=150).fit(X.iloc[tr_i], yy[tr_i])
                    oof[va_i] = m.predict_proba(X.iloc[va_i])[:, 1]
                aucs.append(roc_auc_score(yy, oof))
            rows_out.append({"scheme": scheme, "view": view, "auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
                             "n_scheme_points": int(min(len(X_tr), len(X_te))), "n_test_points": len(X_te)})
            print(f"  adversarial {scheme:16s} {view:28s} AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    return pd.DataFrame(rows_out), pd.DataFrame(ks_out)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    train = load_train()
    test, _labels_not_used = load_test()      # labels are returned by the loader but never touched here
    del _labels_not_used
    classes = event_vocabulary(train)
    c2i = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    ev = train[EVENT].map(c2i).to_numpy()
    seq = train[SEQ_ID].to_numpy()
    pos = train[IDX].to_numpy()
    nxt = np.r_[ev[1:], -1]
    nxt[np.r_[seq[1:] != seq[:-1], True]] = -1

    # ---------------- 1 + 2: label-free comparison against the test inputs
    print("[1/2] adversarial validation against test inputs (no labels)")
    cl_all = Cleaner().fit(train)
    adv, ks = adversarial(cl_all.transform(train), cl_all.transform(test), classes, rng)
    adv.to_csv(OUT / "adversarial_auc.csv", index=False)
    ks.to_csv(OUT / "prefix_length_ks.csv", index=False)
    for r in adv.itertuples():
        log_experiment("validation_design/adversarial", "HGB discriminator (scheme vs test inputs)", "history features: " + r.view,
                       r.scheme, val_logloss="", n_val=r.n_scheme_points + r.n_test_points, params="3 repeats x 5-fold CV; balanced",
                       code=CODE, notes=f"AUC {r.auc_mean:.3f} +/- {r.auc_sd:.3f} (0.5 = indistinguishable from test inputs). No test labels used.")

    # ---------------- 3: scores, noise, ranking under each scheme
    print("[3] model scores under each scheme, 5 folds")
    folds = make_folds(train, n_splits=5, seed=SEED)
    ctx_all = context_matrix(ev, pos, 4)
    records = []
    pooled = {}   # (scheme, model) -> list of (P, y)
    for f in range(5):
        tf = time.time()
        val_ids = set(folds.loc[folds.fold == f, SEQ_ID])
        is_val = np.isin(seq, list(val_ids))
        cl = Cleaner().fit(train[~is_val])
        clean = cl.transform(train)
        fit_pool = np.flatnonzero(~is_val & (nxt >= 0) & (pos >= BURN_IN - 1))   # targets after the burn-in
        fit_rows = np.sort(rng.choice(fit_pool, size=min(N_FIT, len(fit_pool)), replace=False))
        scheme_rows = {}
        for s in SCHEMES:
            r = prediction_rows(train, val_ids, s, seed=SEED + f)
            if s == "all_transitions" and len(r) > MAX_ALL_TRANSITIONS // 5:
                r = np.sort(rng.choice(r, MAX_ALL_TRANSITIONS // 5, replace=False))
            scheme_rows[s] = r
        need = np.unique(np.concatenate([fit_rows] + list(scheme_rows.values())))
        X_all = build_history_features(clean, classes, need)
        where = {r: i for i, r in enumerate(need)}
        Xi = lambda rows: X_all.iloc[[where[r] for r in rows]]

        models = {}
        for o in (1, 2, 3, 4):
            models[f"ngram_order{o}"] = ("ngram", NGramModel(o, beta=8.0, n_classes=K).fit(ctx_all[fit_pool], nxt[fit_pool]), None)
        for name, groups in [("hgb_current_row", ["current"]), ("hgb_history", GROUPS)]:
            cols = columns_for(X_all, groups)
            m = hgb(cols).fit(Xi(fit_rows)[cols], nxt[fit_rows])
            models[name] = ("hgb", m, cols)
        for s, r in scheme_rows.items():
            y = nxt[r]
            for name, (kind, m, cols) in models.items():
                P = m.predict_proba(ctx_all[r]) if kind == "ngram" else to_full_proba(m.predict_proba(Xi(r)[cols]), m.classes_, K)
                records.append({"fold": f, "scheme": s, "model": name, "n": len(r), "logloss": log_loss(P, y)})
                pooled.setdefault((s, name), []).append((P, y))
        print(f"  fold {f} done in {time.time() - tf:.0f}s")

    scores = pd.DataFrame(records)
    scores.to_csv(OUT / "scores_by_fold.csv", index=False)
    model_names = list(dict.fromkeys(scores.model))
    summ = []
    for (s, name), parts in pooled.items():
        P = np.vstack([p for p, _ in parts]); y = np.concatenate([yy for _, yy in parts])
        fs = scores[(scores.scheme == s) & (scores.model == name)].logloss
        summ.append({"scheme": s, "model": name, "n_scored": len(y), "logloss": log_loss(P, y), "se": log_loss_se(P, y),
                     "fold_sd": float(fs.std(ddof=1)), "fold_min": float(fs.min()), "fold_max": float(fs.max())})
    summ = pd.DataFrame(summ)
    ref = summ[summ.scheme == "test_like"].set_index("model").logloss
    summ["bias_vs_test_like"] = summ.apply(lambda r: r.logloss - ref[r.model], axis=1)
    summ.to_csv(OUT / "scheme_summary.csv", index=False)

    rank_rows = []
    ref_rank = ref.reindex(model_names).rank().to_numpy()
    for s in SCHEMES:
        piv = scores[scores.scheme == s].pivot(index="fold", columns="model", values="logloss")[model_names]
        taus = [kendall(piv.iloc[a].rank(), piv.iloc[b].rank()) for a in range(5) for b in range(a + 1, 5)]
        pooled_rank = summ[summ.scheme == s].set_index("model").logloss.reindex(model_names).rank().to_numpy()
        best = summ[summ.scheme == s].sort_values("logloss").model.iloc[0]
        rank_rows.append({"scheme": s, "description": SCHEMES[s], "best_model": best,
                          "kendall_tau_vs_test_like": kendall(pooled_rank, ref_rank),
                          "mean_kendall_tau_between_folds": float(np.mean(taus)),
                          "mean_se": float(summ[summ.scheme == s].se.mean()),
                          "mean_fold_sd": float(summ[summ.scheme == s].fold_sd.mean())})
    ranks = pd.DataFrame(rank_rows)
    ranks.to_csv(OUT / "ranking_agreement.csv", index=False)

    # Paired comparison of the two best models under the test-like schemes (the noise argument in AUDIT.md)
    pair_rows = []
    order = ref.sort_values().index.tolist()
    a, b = order[0], order[1]
    for s in ["test_like", "test_like_plus"]:
        Pa = np.vstack([p for p, _ in pooled[(s, a)]]); Pb = np.vstack([p for p, _ in pooled[(s, b)]])
        y = np.concatenate([yy for _, yy in pooled[(s, a)]])
        d, se = paired_difference(Pa, Pb, y)
        pair_rows.append({"scheme": s, "model_a": a, "model_b": b, "mean_diff_a_minus_b": d, "paired_se": se,
                          "unpaired_se_approx": float(np.hypot(log_loss_se(Pa, y), log_loss_se(Pb, y)))})
    pd.DataFrame(pair_rows).to_csv(OUT / "paired_comparison.csv", index=False)

    for r in summ.itertuples():
        log_experiment("validation_design/scores", r.model,
                       "event history only" if r.model.startswith("ngram") else ("current row" if r.model == "hgb_current_row" else "all history groups"),
                       r.scheme, r.logloss, r.n_scored, r.se, r.fold_sd,
                       params="ngram beta=8" if r.model.startswith("ngram") else f"HGB lr=0.06 leaves=31 min_leaf=80 l2=1 early-stop; N_FIT={N_FIT}",
                       code=CODE, notes=f"5-fold pooled; burn-in targets excluded from fitting; bias vs test_like {r.bias_vs_test_like:+.4f}")
    print(ranks.to_string())
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {OUT}")


if __name__ == "__main__":
    main()
