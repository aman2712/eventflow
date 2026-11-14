"""Loading raw CSVs and schema constants."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TRAIN_CSV = DATA_DIR / "eventflow_train.csv"
TEST_CSV = DATA_DIR / "eventflow_test.csv"
TEST_LABELS_CSV = DATA_DIR / "eventflow_test_labels.csv"

SEQ_ID = "sequence_id"
EVENT = "event_type"
TIME = "timestamp"
IDX = "event_index"
LABEL = "next_event"


def _read_sorted(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if df.duplicated([SEQ_ID, IDX]).any():
        raise ValueError("Duplicate (sequence_id, event_index) after loading; check for overlapping part files.")
    return df.sort_values([SEQ_ID, IDX], kind="stable").reset_index(drop=True)


def load_train(data_dir=DATA_DIR):
    """eventflow_train.csv, or eventflow_train_part_*.csv stitched back together if the file was split."""
    d = Path(data_dir)
    if (d / TRAIN_CSV.name).exists():
        return _read_sorted([d / TRAIN_CSV.name])
    parts = sorted(d.glob("eventflow_train_part_*.csv"))
    if not parts:
        raise FileNotFoundError(f"No {TRAIN_CSV.name} or eventflow_train_part_*.csv in {d}")
    return _read_sorted(parts)


def load_test(data_dir=DATA_DIR):
    """(test prefixes, test labels). Labels are for final evaluation only."""
    d = Path(data_dir)
    return _read_sorted([d / TEST_CSV.name]), pd.read_csv(d / TEST_LABELS_CSV.name)
