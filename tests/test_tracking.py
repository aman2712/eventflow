"""Guards for the experiment log: parallel jobs (a Slurm array) must never share a run_id.

Run from the repo root with:  python -m pytest tests -q
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.tracking import log_experiment  # noqa: E402


def _log_one(log_path, i):
    return log_experiment("test", "model", "features", "scheme", 1.0, 10, notes=str(i), log_path=log_path)


def test_parallel_runs_get_distinct_consecutive_ids(tmp_path):
    log_path = tmp_path / "experiments.csv"
    with ProcessPoolExecutor(8) as pool:
        ids = list(pool.map(partial(_log_one, log_path), range(40)))
    rows = list(csv.DictReader(open(log_path, newline="")))
    assert sorted(ids) == list(range(1, 41))
    assert [int(r["run_id"]) for r in rows] == list(range(1, 41))
