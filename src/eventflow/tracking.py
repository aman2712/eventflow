"""The run log: one row per run in results/experiments.csv.

Every run gets a row with its score, settings, command and git commit, so any number in the report
can be traced back to the code that produced it. Parallel jobs (a Slurm array) lock the file, so
two runs never get the same run_id.
"""
import csv
import contextlib
import datetime as _dt
import subprocess
from pathlib import Path

from .paths import ROOT, RUN_LOG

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
                   val_logloss_se="", fold_sd="", params="", code="", notes="", log_path=RUN_LOG):
    """Append one experiment row and return its run_id. Creates the file with a header if needed."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(log_path):
        return _append(log_path, experiment, model, features, validation, val_logloss, n_val,
                       val_logloss_se, fold_sd, params, code, notes)


@contextlib.contextmanager
def _locked(log_path):
    """Exclusive lock so parallel jobs (e.g. several Slurm runs) never write the same run_id."""
    try:
        import fcntl
    except ImportError:                       # Windows: no lock, single-process use only
        yield
        return
    with open(log_path.with_suffix(".lock"), "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
        except OSError:                       # some network filesystems refuse locks; carry on unlocked
            pass
        yield


def _append(log_path, experiment, model, features, validation, val_logloss, n_val,
            val_logloss_se, fold_sd, params, code, notes):
    new = not log_path.exists()
    if new:
        run_id = 1
    else:
        with open(log_path, newline="") as fh:
            run_id = sum(1 for _ in csv.reader(fh))          # header counts as row 0
    row = {
        "run_id": run_id,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _git_commit(), "experiment": experiment, "model": model, "features": features,
        "validation": validation, "n_val": n_val,
        "val_logloss": round(float(val_logloss), 5) if val_logloss != "" else "",
        "val_logloss_se": round(float(val_logloss_se), 5) if val_logloss_se != "" else "",
        "fold_sd": round(float(fold_sd), 5) if fold_sd != "" else "",
        "params": params, "code": code, "notes": notes,
    }
    with open(log_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return run_id
