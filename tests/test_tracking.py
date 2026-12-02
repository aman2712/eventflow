"""Guards for the run log: parallel jobs (a Slurm array) must never share a run_id."""
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from eventflow.tracking import log_experiment


def _log_one(log_path, i):
    return log_experiment("test", "model", "features", "scheme", 1.0, 10, notes=str(i), log_path=log_path)


def test_parallel_runs_get_distinct_consecutive_ids(tmp_path):
    log_path = tmp_path / "experiments.csv"
    with ProcessPoolExecutor(8) as pool:
        ids = list(pool.map(partial(_log_one, log_path), range(40)))
    rows = list(csv.DictReader(open(log_path, newline="")))
    assert sorted(ids) == list(range(1, 41))
    assert [int(r["run_id"]) for r in rows] == list(range(1, 41))
