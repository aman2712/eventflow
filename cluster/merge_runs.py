"""Merge experiment rows logged on the HPC into the local results/experiments.csv.

    python cluster/merge_runs.py <hpc copy of experiments.csv> [results/experiments.csv]

`make hpc-pull` calls this. Rows already in the local log (same timestamp, experiment, model, features,
validation scheme, code, score and notes) are skipped; new ones are appended with fresh run_ids, so nothing logged
locally or by teammates is ever overwritten.
"""
import csv
import sys
from pathlib import Path

KEY = ("timestamp_utc", "experiment", "model", "features", "validation", "code", "val_logloss", "notes")


def read(path):
    with open(path, newline="") as fh:
        r = csv.DictReader(fh)
        return r.fieldnames, list(r)


def main(remote, local="results/experiments.csv"):
    remote, local = Path(remote), Path(local)
    if not remote.exists():
        print("no experiment log on the HPC yet")
        return
    r_fields, r_rows = read(remote)
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(remote.read_text())
        print(f"copied {len(r_rows)} runs from the HPC")
        return
    l_fields, l_rows = read(local)
    if r_fields != l_fields:
        sys.exit(f"column mismatch between logs:\n  local {l_fields}\n  hpc   {r_fields}")
    seen = {tuple(row[k] for k in KEY) for row in l_rows}
    new = [row for row in r_rows if tuple(row[k] for k in KEY) not in seen]
    next_id = max((int(row["run_id"]) for row in l_rows if row["run_id"].isdigit()), default=0) + 1
    with open(local, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=l_fields)
        for i, row in enumerate(new):
            w.writerow({**row, "run_id": next_id + i})
    print(f"merged {len(new)} new HPC run(s) into {local}" if new else "experiment log already up to date")


if __name__ == "__main__":
    main(*sys.argv[1:])
