"""The final predictions: a blend of two models, trained on all the training data, scored once on the test set.

A study with `kind: submission` (configs/studies/submission.yaml):

  study    the comparison study whose variants are blended (path relative to configs/); its runs'
           saved validation predictions choose the weight, and its configs and seeds are refitted
  blend    [main, other]: the blend is w * main + (1 - w) * other, both averaged over their seeds
  weight_step   the grid of weights tried (default 0.05)

Steps:
1. The weight. For each fold of the study, w is chosen on the other folds' saved predictions and
   scored on that fold, so the reported gain is not chosen on the rows it is scored on. The weight
   used for the test is then chosen on all folds. Nothing is trained in this step.
2. Every run of the two variants is refitted on all 6,500 training sequences and predicts the next
   event of each of the 900 test prefixes. Each refit is one task (a Slurm array task) and is saved
   under results/oof/test_<fingerprint>.npz, so it is never repeated.
3. The blended probabilities go to results/predictions/test_probabilities.csv (one row per test
   sequence, one column per event). Only then are the test labels read, once, to score the blend
   and each model; the scores go to results/predictions/test_scores.csv and the run log.
"""
import json

import numpy as np
import pandas as pd

from .compare import runs, seed_means
from .config import cv_settings, fingerprint, load_yaml, model_function
from .cv import make_final_fold
from .data import SEQ_ID, first_sequences, load_test
from .experiment import training_data
from .features.history import event_vocabulary
from .metrics import log_loss, log_loss_se
from .paths import CONFIG_DIR, PREDICTIONS_DIR, RESULTS_DIR, RUN_LOG, SAMPLE_RUN_LOG
from .tracking import log_experiment

SUBMISSION_DIR = RESULTS_DIR / "predictions"
WEIGHT_STEP = 0.05


def run_study(study, spec, task=None, sample=None):
    parts = blended_runs(spec, sample)
    if task is not None:
        test_predictions(parts[task][1], sample)
        return None
    out = SUBMISSION_DIR if not sample else SUBMISSION_DIR / f"sample{sample}"
    out.mkdir(parents=True, exist_ok=True)
    weights, w = choose_weight(spec, sample)
    weights.to_csv(out / "blend_weight.csv", index=False)
    print(weights.round(4).to_string())

    probabilities, ids, classes = blend_test_predictions(spec, parts, w, sample)
    pd.DataFrame(probabilities["blend"], columns=classes).assign(**{SEQ_ID: ids})[[SEQ_ID, *classes]].to_csv(
        out / "test_probabilities.csv", index=False)
    scores = score_on_test(study, spec, probabilities, ids, classes, w, sample)
    scores.to_csv(out / "test_scores.csv", index=False)
    print(scores.round(4).to_string())
    print(f"-> {out}")
    return scores


def task_count(spec):
    _, comparison = _comparison(spec)
    return sum(len((comparison["variants"][v] or {}).get("seeds", comparison.get("seeds", [None]))) for v in spec["blend"])


def blended_runs(spec, sample=None):
    """(variant, Run) for every seed of the two blended variants, as the comparison study defines them."""
    name, comparison = _comparison(spec)
    return [(v, r) for v, r in runs(name, comparison, sample) if v in spec["blend"]]


def choose_weight(spec, sample=None):
    """(table of the held-out weight check, the weight chosen on all folds), from saved predictions only."""
    todo = blended_runs(spec, sample)
    missing = sorted({r.name for _, r in todo if not r.done})
    if missing:
        raise RuntimeError(f"the weight is chosen on saved validation predictions, and these runs have not been done: {missing}")
    scored = seed_means(todo)
    main, other = (scored[v] for v in spec["blend"])
    y, fold = main["y"], main["fold"]
    grid = np.round(np.arange(0, 1 + 1e-9, spec.get("weight_step", WEIGHT_STEP)), 4)
    blend = lambda w, rows: w * main["P"][rows] + (1 - w) * other["P"][rows]
    best = lambda rows: grid[np.argmin([log_loss(blend(w, rows), y[rows]) for w in grid])]
    table = []
    for f in np.unique(fold):
        held, rest = fold == f, fold != f
        w = best(rest)
        table.append({"fold": int(f), "weight_chosen_on_other_folds": w, "blend_logloss": log_loss(blend(w, held), y[held]),
                      f"{spec['blend'][0]}_logloss": log_loss(main["P"][held], y[held])})
    w = best(np.ones(len(y), bool))
    table.append({"fold": "all", "weight_chosen_on_other_folds": w, "blend_logloss": log_loss(blend(w, slice(None)), y),
                  f"{spec['blend'][0]}_logloss": log_loss(main["P"], y)})
    return pd.DataFrame(table), float(w)


def test_predictions(r, sample=None):
    """(test probabilities, test sequence ids) of one run refitted on all training sequences; saved and reused."""
    path = PREDICTIONS_DIR / f"test_{fingerprint(r.cfg, sample)[0]}.npz"
    if path.exists():
        saved = np.load(path, allow_pickle=False)
        return saved["P"], saved["ids"]
    fold = make_final_fold(training_data(sample), _test_prefixes(sample), cv_settings(r.cfg))
    P = model_function(r.cfg)(fold)
    ids = fold.clean[SEQ_ID].to_numpy()[fold.val_rows].astype(str)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, P=P, ids=ids, config=json.dumps(fingerprint(r.cfg, sample)[1], default=str))
    print(f"{r.name}: refitted on all training sequences, predicted {len(ids)} test prefixes -> {path.name}")
    return P, ids


def blend_test_predictions(spec, parts, w, sample=None):
    """({variant: seed-averaged test probabilities, 'blend': the blend}, test ids, event classes)."""
    by_variant, ids = {}, None
    for variant, r in parts:
        P, part_ids = test_predictions(r, sample)
        if ids is not None and not np.array_equal(ids, part_ids):
            raise ValueError("refits predicted the test prefixes in different orders")
        ids = part_ids
        by_variant.setdefault(variant, []).append(P)
    probabilities = {v: np.mean(Ps, axis=0) for v, Ps in by_variant.items()}
    main, other = spec["blend"]
    probabilities["blend"] = w * probabilities[main] + (1 - w) * probabilities[other]
    classes = event_vocabulary(training_data(sample))
    return probabilities, ids, classes


def score_on_test(study, spec, probabilities, ids, classes, w, sample=None):
    """Log Loss of the blend and of each model on the test labels: the one place the labels are read."""
    _, labels = load_test()
    answer = labels.set_index(SEQ_ID)["next_event"].reindex(ids)
    if answer.isna().any():
        raise ValueError("some test prefixes have no label")
    y = answer.map({c: i for i, c in enumerate(classes)}).to_numpy()
    rows = []
    for name, P in probabilities.items():
        loss, se = log_loss(P, y), log_loss_se(P, y)
        description = f"{w:g} {spec['blend'][0]} + {1 - w:g} {spec['blend'][1]}" if name == "blend" else name
        rows.append({"model": name, "description": description, "test_logloss": loss, "se": se,
                     "accuracy": float((P.argmax(1) == y).mean()), "n_test": len(y)})
        log_experiment(f"{study}/{name}", name, description, "test set (final evaluation)", loss, len(y), se, "",
                       params=json.dumps({"blend_weight": w, "blend": spec["blend"]}),
                       code=f"python -m eventflow study configs/studies/{study}.yaml",
                       notes="trained on all training sequences; the test labels are used here only",
                       log_path=RUN_LOG if sample is None else SAMPLE_RUN_LOG)
    return pd.DataFrame(rows)


def _comparison(spec):
    path = CONFIG_DIR / spec["study"]
    return path.stem, load_yaml(path)


def _test_prefixes(sample=None):
    test, _ = load_test()
    return first_sequences(test, max(sample // 7, 20)) if sample else test
