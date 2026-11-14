"""Append one row per run to results/experiments.csv.

Every experiment that informs a decision in the report gets a row here, so any number in
the write-up can be traced back to the code and settings that produced it.
"""
import csv
import datetime as _dt
import fcntl
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG_PATH = ROOT / "results" / "experiments.csv"

FIELDS = [
    "run_id", "timestamp_utc", "git_commit", "experiment", "model", "features", "validation",
    "n_val", "val_logloss", "val_logloss_se", "fold_sd", "params", "code", "notes",
]


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "n/a"


def log_experiment(experiment, model, features, validation, val_logloss, n_val,
                   val_logloss_se="", fold_sd="", params="", code="", notes="", log_path=LOG_PATH):
    """Append one experiment row and return its run_id. Creates the file with a header if needed.

    The file is locked while the run_id is chosen and the row written, so jobs running in parallel
    (e.g. a Slurm array) never get the same run_id.
    """
    row = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _git_commit(), "experiment": experiment, "model": model, "features": features,
        "validation": validation, "n_val": n_val, "val_logloss": _rounded(val_logloss),
        "val_logloss_se": _rounded(val_logloss_se), "fold_sd": _rounded(fold_sd),
        "params": params, "code": code, "notes": notes,
    }
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a+", newline="") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)                         # released when the file closes
        fh.seek(0)
        rows_so_far = sum(1 for _ in csv.reader(fh))           # header counts as row 0
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if rows_so_far == 0:
            writer.writeheader()
        row["run_id"] = max(rows_so_far, 1)
        writer.writerow(row)
    return row["run_id"]


def _rounded(value):
    return round(float(value), 5) if value != "" else ""
