"""Loading the raw CSVs, the column names every module shares, and sanity checks on the raw data."""
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA_DIR

TRAIN_CSV = "eventflow_train.csv"
TEST_CSV = "eventflow_test.csv"
TEST_LABELS_CSV = "eventflow_test_labels.csv"

SEQ_ID = "sequence_id"
EVENT = "event_type"
TIME = "timestamp"
IDX = "event_index"

# Test prefixes are whole sequences cut this many events before their end (data audit: KS p = 0.78).
CUT_FROM_END = 30
# Test prefixes are 90-220 events long, so training sequences are 120-250.
PREFIX_MIN, PREFIX_MAX = 90, 220


def load_train(data_dir=DATA_DIR):
    """eventflow_train.csv, or the eventflow_train_part_*.csv files it was split into."""
    data_dir = Path(data_dir)
    if (data_dir / TRAIN_CSV).exists():
        return _read_sorted([data_dir / TRAIN_CSV])
    parts = sorted(data_dir.glob("eventflow_train_part_*.csv"))
    if not parts:
        raise FileNotFoundError(f"no {TRAIN_CSV} or eventflow_train_part_*.csv in {data_dir}")
    return _read_sorted(parts)


def load_test(data_dir=DATA_DIR):
    """(test prefixes, test labels). The labels are for the final evaluation only."""
    data_dir = Path(data_dir)
    return _read_sorted([data_dir / TEST_CSV]), pd.read_csv(data_dir / TEST_LABELS_CSV)


def first_sequences(df, n):
    """The rows of the first `n` sequences: a small, fast copy of the data for checks and tests."""
    keep = df[SEQ_ID].drop_duplicates().iloc[:n]
    return df[df[SEQ_ID].isin(keep)].reset_index(drop=True)


def validate_raw(df, is_test=False):
    """Checks that must hold for the delivered data. Raises ValueError listing every violation."""
    problems = []
    if df.duplicated([SEQ_ID, IDX]).any():
        problems.append("duplicate (sequence_id, event_index)")
    if not np.array_equal(df.groupby(SEQ_ID).cumcount().to_numpy(), df[IDX].to_numpy()):
        problems.append("event_index is not 0..L-1 in every sequence")
    if (df.groupby(SEQ_ID)[TIME].diff() <= 0).any():
        problems.append("timestamps are not strictly increasing within a sequence")
    if df[EVENT].isna().any():
        problems.append("missing event_type")
    lengths = df.groupby(SEQ_ID).size()
    shortest, longest = (PREFIX_MIN, PREFIX_MAX) if is_test else (PREFIX_MIN + CUT_FROM_END, PREFIX_MAX + CUT_FROM_END)
    if lengths.min() < shortest or lengths.max() > longest:
        problems.append(f"sequence lengths {lengths.min()}-{lengths.max()} are outside [{shortest}, {longest}]")
    if problems:
        raise ValueError("; ".join(problems))
    return True


def _read_sorted(paths):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if df.duplicated([SEQ_ID, IDX]).any():
        raise ValueError("duplicate (sequence_id, event_index) after loading: do the part files overlap?")
    return df.sort_values([SEQ_ID, IDX], kind="stable").reset_index(drop=True)
