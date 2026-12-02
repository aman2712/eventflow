"""The validation-design study: which local validation scheme should model selection use?

A study with `kind: validation_design` (configs/studies/validation_design.yaml). About 15-20
minutes on a laptop CPU.

The brief asks for model selection on splits built from the training data, with the test labels
kept for the final evaluation. So this study never reads eventflow_test_labels.csv. It compares
the four schemes in splits.SCHEMES with three label-free checks:

1. Adversarial validation. Can a classifier tell each scheme's prediction points from the 900 real
   test prediction points (the last observed row of each test prefix), using inputs only? An AUC
   near 0.5 means "looks like the test". Run with all features, and again without the explicitly
   positional ones.
2. Prefix-length match: a KS test between each scheme's prefix lengths and the test's.
3. Scores, noise and ranking. Six models (n-gram orders 1-4, gradient boosting on the current row,
   gradient boosting on the history features) are trained on the training folds of a 5-fold
   sequence split and scored under every scheme on the held-out folds: pooled Log Loss and its
   standard error, the fold-to-fold spread, and whether each scheme ranks the models the way the
   test-like scheme does.

This study predates the shared runner and keeps its own procedure so its logged numbers
reproduce: 120,000 random training rows per fold and the seven feature groups that existed then.
Tables go to results/validation_design/, and one row per (model, scheme) and per adversarial check
goes to the run log.
"""
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .cleaning import Cleaner
from .data import EVENT, IDX, SEQ_ID, first_sequences, load_test, load_train
from .features.history import build_history_features, columns_for, event_vocabulary
from .metrics import log_loss, log_loss_se, paired_difference, to_full_proba
from .models.hgb import make_hgb
from .models.ngram import NGramModel, context_matrix
from .paths import VALIDATION_DESIGN_DIR
from .splits import BURN_IN, SCHEMES, make_folds, prediction_rows
from .tracking import log_experiment

SEED = 2210
N_FIT = 120_000                # training rows per fold for the boosted models
MAX_ALL_TRANSITIONS = 60_000   # cap on scored rows for the all_transitions scheme (random subset)
ADVERSARIAL_POINTS = 20_000
ADVERSARIAL_REPEATS = 3
COMMAND = "python -m eventflow study configs/studies/validation_design.yaml"
STUDY_GROUPS = ["current", "lags", "counts", "recency", "time", "sensor_change", "sensor_baseline"]
NGRAM_ORDERS = (1, 2, 3, 4)


def run_study(study, spec, task=None, sample=None):
    t0 = time.time()
    out = VALIDATION_DESIGN_DIR if not sample else VALIDATION_DESIGN_DIR / f"sample{sample}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    train = load_train()
    test, _ = load_test()                      # the labels are returned by the loader and never touched
    if sample:
        train, test = first_sequences(train, sample), first_sequences(test, max(sample // 7, 20))
    classes = event_vocabulary(train)

    print("[1/2] adversarial validation against the test inputs (no labels)")
    cleaner = Cleaner().fit(train)
    adversarial_auc, prefix_ks = adversarial(cleaner.transform(train), cleaner.transform(test), classes, rng)
    adversarial_auc.to_csv(out / "adversarial_auc.csv", index=False)
    prefix_ks.to_csv(out / "prefix_length_ks.csv", index=False)
    _log_adversarial(adversarial_auc)

    print("[2/2] model scores under each scheme, 5 folds")
    scores, pooled = scheme_scores(train, classes, rng)
    scores.to_csv(out / "scores_by_fold.csv", index=False)
    summary = summarise(scores, pooled)
    summary.to_csv(out / "scheme_summary.csv", index=False)
    ranks = ranking_agreement(scores, summary)
    ranks.to_csv(out / "ranking_agreement.csv", index=False)
    paired_comparison(summary, pooled).to_csv(out / "paired_comparison.csv", index=False)
    _log_scores(summary)
    print(ranks.to_string())
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


def task_count(spec):
    return 1


def adversarial(train_clean, test_clean, classes, rng):
    """AUC of telling each scheme's prediction points from the test's, and a KS test on prefix lengths."""
    test_seq = test_clean[SEQ_ID].to_numpy()
    test_rows = np.flatnonzero(np.r_[test_seq[1:] != test_seq[:-1], True])
    X_test = build_history_features(test_clean, classes, test_rows)
    positional = [c for c in X_test.columns if c in ("position", "elapsed") or c.endswith("_sofar")]
    test_lengths = test_clean.groupby(SEQ_ID).size().to_numpy()
    all_ids = set(train_clean[SEQ_ID].unique())
    auc_rows, ks_rows = [], []
    for scheme in SCHEMES:
        rows = prediction_rows(train_clean, all_ids, scheme, seed=SEED)
        if len(rows) > ADVERSARIAL_POINTS:
            rows = np.sort(rng.choice(rows, ADVERSARIAL_POINTS, replace=False))
        X_scheme = build_history_features(train_clean, classes, rows)
        prefix_lengths = train_clean[IDX].to_numpy()[rows] + 1
        ks = stats.ks_2samp(prefix_lengths, test_lengths)
        ks_rows.append({"scheme": scheme, "n_points": len(rows), "prefix_len_min": int(prefix_lengths.min()),
                        "prefix_len_max": int(prefix_lengths.max()), "prefix_len_mean": float(prefix_lengths.mean()),
                        "ks_stat_vs_test": float(ks.statistic), "ks_p_vs_test": float(ks.pvalue)})
        for view, drop in [("all features", []), ("without positional features", positional)]:
            columns = [c for c in X_test.columns if c not in drop]
            aucs = [_discriminator_auc(X_scheme, X_test, columns, rng, repeat) for repeat in range(ADVERSARIAL_REPEATS)]
            auc_rows.append({"scheme": scheme, "view": view, "auc_mean": float(np.mean(aucs)),
                             "auc_sd": float(np.std(aucs)), "n_scheme_points": int(min(len(X_scheme), len(X_test))),
                             "n_test_points": len(X_test)})
            print(f"  adversarial {scheme:16s} {view:28s} AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    return pd.DataFrame(auc_rows), pd.DataFrame(ks_rows)


def _discriminator_auc(X_scheme, X_test, columns, rng, repeat):
    """Cross-validated AUC of a classifier separating a balanced sample of scheme points from test points."""
    pick = rng.choice(len(X_scheme), size=min(len(X_scheme), len(X_test)), replace=False)
    X = pd.concat([X_scheme.iloc[pick][columns], X_test[columns]], ignore_index=True)
    y = np.r_[np.zeros(len(pick)), np.ones(len(X_test))]
    scores = np.zeros(len(X))
    for fit, held in StratifiedKFold(5, shuffle=True, random_state=SEED + repeat).split(X, y):
        model = make_hgb(columns, seed=SEED + repeat, max_iter=150).fit(X.iloc[fit], y[fit])
        scores[held] = model.predict_proba(X.iloc[held])[:, 1]
    return roc_auc_score(y, scores)


def scheme_scores(train, classes, rng):
    """(per-fold scores of every model under every scheme, pooled (P, y) per (scheme, model))."""
    code = {c: i for i, c in enumerate(classes)}
    ev = train[EVENT].map(code).to_numpy()
    seq, pos = train[SEQ_ID].to_numpy(), train[IDX].to_numpy()
    next_ev = np.r_[ev[1:], -1]
    next_ev[np.r_[seq[1:] != seq[:-1], True]] = -1
    contexts = context_matrix(ev, pos, max(NGRAM_ORDERS))
    assignment = make_folds(train, n_splits=5, seed=SEED)
    records, pooled = [], {}
    for f in range(5):
        t0 = time.time()
        val_ids = set(assignment.loc[assignment.fold == f, SEQ_ID])
        is_val = np.isin(seq, list(val_ids))
        clean = Cleaner().fit(train[~is_val]).transform(train)
        fit_pool = np.flatnonzero(~is_val & (next_ev >= 0) & (pos >= BURN_IN - 1))       # targets after the burn-in
        fit_rows = np.sort(rng.choice(fit_pool, size=min(N_FIT, len(fit_pool)), replace=False))
        scheme_rows = _scheme_rows(train, val_ids, f, rng)
        needed = np.unique(np.concatenate([fit_rows] + list(scheme_rows.values())))
        X_all = build_history_features(clean, classes, needed)
        position_in = {r: i for i, r in enumerate(needed)}
        features = lambda rows: X_all.iloc[[position_in[r] for r in rows]]
        models = _fit_models(contexts, next_ev, fit_pool, fit_rows, features, X_all, len(classes))
        for scheme, rows in scheme_rows.items():
            for name, predict in models.items():
                P = predict(rows)
                records.append({"fold": f, "scheme": scheme, "model": name, "n": len(rows), "logloss": log_loss(P, next_ev[rows])})
                pooled.setdefault((scheme, name), []).append((P, next_ev[rows]))
        print(f"  fold {f} done in {time.time() - t0:.0f}s")
    return pd.DataFrame(records), pooled


def _scheme_rows(train, val_ids, f, rng):
    rows = {}
    for scheme in SCHEMES:
        r = prediction_rows(train, val_ids, scheme, seed=SEED + f)
        if scheme == "all_transitions" and len(r) > MAX_ALL_TRANSITIONS // 5:
            r = np.sort(rng.choice(r, MAX_ALL_TRANSITIONS // 5, replace=False))
        rows[scheme] = r
    return rows


def _fit_models(contexts, next_ev, fit_pool, fit_rows, features, X_all, k):
    """{name: rows -> probabilities} for the six models of the study."""
    models = {}
    for order in NGRAM_ORDERS:
        ngram = NGramModel(order, beta=8.0, n_classes=k).fit(contexts[fit_pool], next_ev[fit_pool])
        models[f"ngram_order{order}"] = lambda rows, m=ngram: m.predict_proba(contexts[rows])
    for name, groups in [("hgb_current_row", ["current"]), ("hgb_history", STUDY_GROUPS)]:
        columns = columns_for(X_all, groups)
        hgb = make_hgb(columns).fit(features(fit_rows)[columns], next_ev[fit_rows])
        models[name] = lambda rows, m=hgb, c=columns: to_full_proba(m.predict_proba(features(rows)[c]), m.classes_, k)
    return models


def summarise(scores, pooled):
    rows = []
    for (scheme, name), parts in pooled.items():
        P, y = np.vstack([p for p, _ in parts]), np.concatenate([t for _, t in parts])
        per_fold = scores[(scores.scheme == scheme) & (scores.model == name)].logloss
        rows.append({"scheme": scheme, "model": name, "n_scored": len(y), "logloss": log_loss(P, y),
                     "se": log_loss_se(P, y), "fold_sd": float(per_fold.std(ddof=1)),
                     "fold_min": float(per_fold.min()), "fold_max": float(per_fold.max())})
    summary = pd.DataFrame(rows)
    test_like = summary[summary.scheme == "test_like"].set_index("model").logloss
    summary["bias_vs_test_like"] = summary.apply(lambda r: r.logloss - test_like[r.model], axis=1)
    return summary


def ranking_agreement(scores, summary):
    names = list(dict.fromkeys(scores.model))
    test_like_rank = summary[summary.scheme == "test_like"].set_index("model").logloss.reindex(names).rank().to_numpy()
    rows = []
    for scheme in SCHEMES:
        per_fold = scores[scores.scheme == scheme].pivot(index="fold", columns="model", values="logloss")[names]
        between_folds = [_kendall(per_fold.iloc[a].rank(), per_fold.iloc[b].rank())
                         for a in range(5) for b in range(a + 1, 5)]
        mine = summary[summary.scheme == scheme]
        rows.append({"scheme": scheme, "description": SCHEMES[scheme],
                     "best_model": mine.sort_values("logloss").model.iloc[0],
                     "kendall_tau_vs_test_like": _kendall(mine.set_index("model").logloss.reindex(names).rank().to_numpy(),
                                                          test_like_rank),
                     "mean_kendall_tau_between_folds": float(np.mean(between_folds)),
                     "mean_se": float(mine.se.mean()), "mean_fold_sd": float(mine.fold_sd.mean())})
    return pd.DataFrame(rows)


def paired_comparison(summary, pooled):
    """The two best models compared paired and unpaired: how much pairing shrinks the noise."""
    order = summary[summary.scheme == "test_like"].sort_values("logloss").model.tolist()
    a, b = order[0], order[1]
    rows = []
    for scheme in ["test_like", "test_like_plus"]:
        Pa = np.vstack([p for p, _ in pooled[(scheme, a)]])
        Pb = np.vstack([p for p, _ in pooled[(scheme, b)]])
        y = np.concatenate([t for _, t in pooled[(scheme, a)]])
        diff, se = paired_difference(Pa, Pb, y)
        rows.append({"scheme": scheme, "model_a": a, "model_b": b, "mean_diff_a_minus_b": diff, "paired_se": se,
                     "unpaired_se_approx": float(np.hypot(log_loss_se(Pa, y), log_loss_se(Pb, y)))})
    return pd.DataFrame(rows)


def _kendall(a, b):
    return float(stats.kendalltau(a, b).statistic)


def _log_adversarial(table):
    for r in table.itertuples():
        log_experiment("validation_design/adversarial", "HGB discriminator (scheme vs test inputs)",
                       "history features: " + r.view, r.scheme, val_logloss="", n_val=r.n_scheme_points + r.n_test_points,
                       params="3 repeats x 5-fold CV; balanced", code=COMMAND,
                       notes=f"AUC {r.auc_mean:.3f} +/- {r.auc_sd:.3f} (0.5 = indistinguishable from test inputs). "
                             "No test labels used.")


def _log_scores(summary):
    for r in summary.itertuples():
        if r.model.startswith("ngram"):
            features, params = "event history only", "ngram beta=8"
        else:
            features = "current row" if r.model == "hgb_current_row" else "all history groups"
            params = f"HGB lr=0.06 leaves=31 min_leaf=80 l2=1 early-stop; N_FIT={N_FIT}"
        log_experiment("validation_design/scores", r.model, features, r.scheme, r.logloss, r.n_scored, r.se, r.fold_sd,
                       params=params, code=COMMAND,
                       notes=f"5-fold pooled; burn-in targets excluded from fitting; bias vs test_like {r.bias_vs_test_like:+.4f}")
