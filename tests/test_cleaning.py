"""Guards for the audit's two non-negotiable rules: no future information, no surprises in the raw data.

Run from the repo root with:  python -m pytest tests -q   (or: python tests/test_cleaning.py)
Needs the EventFlow CSVs in data/raw/ (or the eventflow_train_part_*.csv split files).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eventflow.cleaning import Cleaner, validate_raw  # noqa: E402
from eventflow.data import SEQ_ID as ID, load_test, load_train  # noqa: E402
from eventflow.splits import make_cutoffs, make_folds, truncate  # noqa: E402

_train = load_train()
_ids = _train[ID].drop_duplicates().iloc[:200]
SMALL = _train[_train[ID].isin(_ids)].reset_index(drop=True)


def test_raw_integrity():
    test, _ = load_test()
    assert validate_raw(_train)
    assert validate_raw(test, is_test=True)


def test_cleaner_is_causal():
    """Cleaning a prefix must give exactly the same rows as cleaning the full sequence, then cutting."""
    cl = Cleaner().fit(SMALL)
    full = cl.transform(SMALL)
    cuts = make_cutoffs(SMALL, n_random=2, seed=0)
    prefix, _ = truncate(SMALL, cuts)
    for cut_id, part in prefix.groupby("cut_id"):
        p = len(part)
        sid = part[ID].iloc[0]
        a = cl.transform(part.drop(columns="cut_id")).reset_index(drop=True)
        b = full[full[ID] == sid].iloc[:p].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b[a.columns], check_dtype=False)


def test_folds_are_sequence_disjoint_and_balanced():
    f = make_folds(_train, n_splits=5)
    assert f[ID].is_unique
    counts = f["fold"].value_counts()
    assert counts.max() - counts.min() <= 1


def test_cutoffs_match_test_construction():
    c = make_cutoffs(_train)
    L = _train.groupby(ID).size()
    tl = c[c["kind"] == "test_like"].set_index(ID)["prefix_len"]
    assert (tl == L.loc[tl.index] - 30).all()
    assert c["prefix_len"].between(90, 220).all()


def test_noise_and_redundant_columns_dropped():
    out = Cleaner().fit(SMALL).transform(SMALL)
    assert not any(c.startswith("telemetry_ch_") for c in out.columns)
    assert "subsystem" not in out.columns
    assert out[[c for c in ["load_reading", "temperature_reading", "coolant_flow"]]].notna().all().all()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("passed", name)
