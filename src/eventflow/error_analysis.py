"""Error analysis of the final model, from the saved predictions of a comparison study.

A study with `kind: error_analysis` (configs/studies/error_analysis.yaml):

  study         the comparison study whose runs are analysed (path relative to configs/)
  model         the variant analysed (its seeds are averaged, as in the comparison table)
  compare_with  a variant scored on the same rows, compared row by row (optional)

It trains nothing: if a run of those variants has not been done, it stops and names it. Tables go
to results/error_analysis/:

  per_class          by true next event: share of rows, mean loss, share of the total loss, top-1
                     recall, mean probability given to the truth, and the difference from `compare_with`
  confusions         the most frequent (true event, predicted event) mistakes
  by_context         mean loss by current event, by whether the next event repeats the current one,
                     by prefix length, by the gap since the last event, and by kind of cutoff
  calibration        mean confidence against accuracy in bins of confidence, and the expected
                     calibration error (ECE)
  hardest            the rows with the highest loss, with their last events
  summary            overall loss, accuracy, mean predictive entropy and ECE

Mean predictive entropy is what the loss would be if the model were perfectly calibrated, so the
gap between it and the loss shows how much of the loss is miscalibration rather than uncertainty.
"""
import numpy as np
import pandas as pd

from .compare import runs, seed_means
from .config import load_yaml
from .data import CUT_FROM_END, EVENT, IDX, SEQ_ID, TIME
from .experiment import training_data
from .features.history import event_vocabulary, short_name
from .metrics import log_loss, nll
from .paths import CONFIG_DIR, ERROR_ANALYSIS_DIR

CONFIDENCE_BINS = 10
TOP_CONFUSIONS = 15
HARDEST_ROWS = 20
HISTORY_SHOWN = 6
PREFIX_BINS = [89, 120, 150, 180, 220]
GAP_QUANTILES = 4


def run_study(study, spec, task=None, sample=None):
    out = ERROR_ANALYSIS_DIR if not sample else ERROR_ANALYSIS_DIR / f"sample{sample}"
    out.mkdir(parents=True, exist_ok=True)
    scored = saved_predictions(spec, sample)
    model = scored[spec["model"]]
    other = scored.get(spec.get("compare_with"))
    rows = row_context(model["rows"], sample)
    classes = event_vocabulary(training_data(sample))
    tables = {
        "summary": summary(model, other, spec),
        "per_class": per_class(model, other, classes),
        "confusions": confusions(model, classes),
        "by_context": by_context(model, other, rows, classes),
        "calibration": calibration(model),
        "hardest": hardest(model, rows, classes),
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"\n{name}\n{table.round(4).head(20).to_string()}")
    print(f"-> {out}")
    return tables


def task_count(spec):
    return 1


def saved_predictions(spec, sample=None):
    """{variant: seed-averaged predictions} for the analysed variants; fails if any run is missing."""
    study_path = CONFIG_DIR / spec["study"]
    wanted = {spec["model"], spec.get("compare_with")} - {None}
    todo = [(v, r) for v, r in runs(study_path.stem, load_yaml(study_path), sample) if v in wanted]
    missing = sorted({r.name for _, r in todo if not r.done})
    if missing:
        raise RuntimeError(f"these runs have not been done yet, so there is nothing to analyse: {missing}. "
                           f"Run `python -m eventflow study {spec['study']}` first (configs/ is the base folder).")
    if not todo or {v for v, _ in todo} != wanted:
        raise ValueError(f"{sorted(wanted)} are not all variants of {spec['study']}")
    return seed_means(todo)


def row_context(rows, sample=None):
    """What was known at each validation row: current event, prefix length, last gap, kind of cutoff."""
    train = training_data(sample)
    seq = train[SEQ_ID].to_numpy()
    length = train.groupby(SEQ_ID)[IDX].transform("size").to_numpy()
    gap = train.groupby(SEQ_ID)[TIME].diff().to_numpy()
    return pd.DataFrame({
        "sequence": seq[rows], "row": rows, "current": train[EVENT].to_numpy()[rows],
        "prefix_length": train[IDX].to_numpy()[rows] + 1, "gap": gap[rows],
        "cutoff": np.where(train[IDX].to_numpy()[rows] + 1 == length[rows] - CUT_FROM_END, "test_like", "random"),
        "history": [" ".join(short_name(e) for e in train[EVENT].to_numpy()[max(r - HISTORY_SHOWN + 1, 0):r + 1])
                    for r in rows],
    })


def summary(model, other, spec):
    P, y = model["P"], model["y"]
    entropy = -(P * np.log(np.clip(P, 1e-15, 1))).sum(1).mean()
    row = {"model": spec["model"], "rows": len(y), "logloss": log_loss(P, y), "accuracy": float((P.argmax(1) == y).mean()),
           "mean_entropy": float(entropy), "ece": _ece(P, y)}
    if other is not None:
        row["compare_with"], row["compare_logloss"] = spec["compare_with"], log_loss(other["P"], y)
    return pd.DataFrame([row])


def per_class(model, other, classes):
    P, y = model["P"], model["y"]
    loss = nll(P, y)
    table = pd.DataFrame({"true": np.asarray(classes)[y], "loss": loss, "hit": P.argmax(1) == y,
                          "p_true": P[np.arange(len(y)), y]})
    if other is not None:
        table["diff_vs_other"] = loss - nll(other["P"], y)
    out = table.groupby("true").agg(share=("loss", "size"), mean_loss=("loss", "mean"), recall=("hit", "mean"),
                                    mean_p_true=("p_true", "mean"),
                                    **({"diff_vs_other": ("diff_vs_other", "mean")} if other is not None else {}))
    out["share"] = out["share"] / len(y)
    out["share_of_loss"] = out["share"] * out["mean_loss"] / loss.mean()
    return out.sort_values("share_of_loss", ascending=False).reset_index()


def confusions(model, classes):
    P, y = model["P"], model["y"]
    predicted = P.argmax(1)
    wrong = predicted != y
    pairs = pd.DataFrame({"true": np.asarray(classes)[y[wrong]], "predicted": np.asarray(classes)[predicted[wrong]]})
    counts = pairs.value_counts().rename("count").reset_index()
    counts["share_of_errors"] = counts["count"] / wrong.sum()
    return counts.head(TOP_CONFUSIONS)


def by_context(model, other, rows, classes):
    P, y = model["P"], model["y"]
    frame = rows.assign(loss=nll(P, y), hit=P.argmax(1) == y)
    if other is not None:
        frame["diff_vs_other"] = frame["loss"] - nll(other["P"], y)
    frame["next_repeats_current"] = frame["current"].to_numpy() == np.asarray(classes)[y]
    frame["prefix_bin"] = pd.cut(frame["prefix_length"], PREFIX_BINS).astype(str)
    frame["gap_quartile"] = pd.qcut(frame["gap"], GAP_QUANTILES, labels=[f"Q{i + 1}" for i in range(GAP_QUANTILES)]).astype(str)
    parts = []
    for factor in ["current", "next_repeats_current", "prefix_bin", "gap_quartile", "cutoff"]:
        grouped = frame.groupby(factor).agg(rows=("loss", "size"), mean_loss=("loss", "mean"), accuracy=("hit", "mean"),
                                            **({"diff_vs_other": ("diff_vs_other", "mean")} if other is not None else {}))
        parts.append(grouped.reset_index().rename(columns={factor: "value"}).assign(factor=factor))
    table = pd.concat(parts, ignore_index=True)
    return table[["factor", "value"] + [c for c in table.columns if c not in ("factor", "value")]]


def calibration(model):
    P, y = model["P"], model["y"]
    confidence, hit = P.max(1), P.argmax(1) == y
    bins = np.minimum((confidence * CONFIDENCE_BINS).astype(int), CONFIDENCE_BINS - 1)
    table = pd.DataFrame({"bin": bins, "confidence": confidence, "hit": hit}).groupby("bin").agg(
        rows=("hit", "size"), mean_confidence=("confidence", "mean"), accuracy=("hit", "mean")).reset_index()
    table["bin"] = [f"{b / CONFIDENCE_BINS:.1f}-{(b + 1) / CONFIDENCE_BINS:.1f}" for b in table["bin"]]
    table["gap"] = table["accuracy"] - table["mean_confidence"]
    return table


def hardest(model, rows, classes):
    P, y = model["P"], model["y"]
    loss = nll(P, y)
    worst = np.argsort(-loss)[:HARDEST_ROWS]
    return rows.iloc[worst].assign(true=np.asarray(classes)[y[worst]], predicted=np.asarray(classes)[P[worst].argmax(1)],
                                   p_true=P[worst, y[worst]], p_predicted=P[worst].max(1), loss=loss[worst])[
        ["sequence", "prefix_length", "cutoff", "history", "true", "predicted", "p_true", "p_predicted", "loss"]]


def _ece(P, y):
    confidence, hit = P.max(1), P.argmax(1) == y
    bins = np.minimum((confidence * CONFIDENCE_BINS).astype(int), CONFIDENCE_BINS - 1)
    return float(sum(abs(hit[bins == b].mean() - confidence[bins == b].mean()) * (bins == b).mean()
                     for b in np.unique(bins)))

