"""Guards for the data audit's two rules: no future information, and no surprises in the raw data."""
import pandas as pd

from eventflow.cleaning import Cleaner
from eventflow.data import SEQ_ID, load_test, validate_raw
from eventflow.splits import make_cutoffs, make_folds, truncate

from conftest import TRAIN, small

SMALL = small(200)


def test_raw_data_passes_its_checks():
    test, _ = load_test()
    assert validate_raw(TRAIN)
    assert validate_raw(test, is_test=True)


def test_cleaning_a_prefix_equals_cleaning_the_sequence_then_cutting():
    cleaner = Cleaner().fit(SMALL)
    full = cleaner.transform(SMALL)
    prefixes, _ = truncate(SMALL, make_cutoffs(SMALL, n_random=2, seed=0))
    for _, part in prefixes.groupby("cut_id"):
        a = cleaner.transform(part.drop(columns="cut_id")).reset_index(drop=True)
        b = full[full[SEQ_ID] == part[SEQ_ID].iloc[0]].iloc[:len(part)].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b[a.columns], check_dtype=False)


def test_folds_hold_out_whole_sequences_in_equal_shares():
    folds = make_folds(TRAIN, n_splits=5)
    assert folds[SEQ_ID].is_unique
    counts = folds["fold"].value_counts()
    assert counts.max() - counts.min() <= 1


def test_test_like_cutoffs_match_how_the_test_set_was_built():
    cutoffs = make_cutoffs(TRAIN)
    lengths = TRAIN.groupby(SEQ_ID).size()
    test_like = cutoffs[cutoffs["kind"] == "test_like"].set_index(SEQ_ID)["prefix_len"]
    assert (test_like == lengths.loc[test_like.index] - 30).all()
    assert cutoffs["prefix_len"].between(90, 220).all()


def test_noise_and_redundant_columns_are_dropped_and_sensors_filled():
    out = Cleaner().fit(SMALL).transform(SMALL)
    assert not any(c.startswith("telemetry_ch_") for c in out.columns)
    assert "subsystem" not in out.columns
    assert out[["load_reading", "temperature_reading", "coolant_flow"]].notna().all().all()
