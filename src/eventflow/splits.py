"""Validation splits: whole sequences are held out, and each held-out sequence is cut into prefixes.

Why this design (the data audit, notebooks/02_data_audit.ipynb):
* a test prefix is a full sequence cut CUT_FROM_END = 30 events before its end;
* the first BURN_IN = 30 events of a sequence behave differently and the test never asks about them;
* random cutoffs with prefix lengths in [90, 220] have the same next-event mix as the test labels
  (chi-squared p = 0.81), so adding two of them per sequence cuts noise without changing the target.
"""
import numpy as np
import pandas as pd

from .data import CUT_FROM_END, EVENT, PREFIX_MAX, PREFIX_MIN, SEQ_ID

BURN_IN = 30
SEED = 2210
RANDOM_CUTOFFS = 2

SCHEMES = {
    "all_transitions": "every transition of each held-out sequence (the template notebook's split)",
    "random_any": "one cutoff per held-out sequence, uniform over the whole sequence",
    "test_like": "one cutoff per held-out sequence at prefix = L - 30 (how the test set was built)",
    "test_like_plus": "test_like plus two random cutoffs with prefix in [90, min(220, L-1)]",
}


def make_folds(df, n_splits=5, seed=SEED):
    """Assign every sequence to one of `n_splits` folds at random. Returns DataFrame[sequence_id, fold]."""
    ids = df[SEQ_ID].drop_duplicates().to_numpy()
    order = np.random.default_rng(seed).permutation(len(ids))
    fold = np.empty(len(ids), int)
    fold[order] = np.arange(len(ids)) % n_splits
    return pd.DataFrame({SEQ_ID: ids, "fold": fold})


def prediction_rows(df, val_ids, scheme, seed=SEED):
    """Row numbers of the last observed event of every validation prefix of the sequences in `val_ids`.

    `df` is sorted by sequence and index; the answer for prediction row r is the event at r + 1.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; choose from {list(SCHEMES)}")
    rng = np.random.default_rng(seed)
    seq = df[SEQ_ID].to_numpy()
    starts = np.r_[0, np.flatnonzero(seq[1:] != seq[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(seq)])
    held_out = np.isin(seq[starts], list(val_ids))
    rows = [_prefix_ends(start, length, scheme, rng) for start, length in zip(starts[held_out], lengths[held_out])]
    return np.concatenate([np.asarray(r, int) for r in rows])


def _prefix_ends(start, length, scheme, rng):
    if scheme == "all_transitions":
        return np.arange(start, start + length - 1)
    if scheme == "random_any":
        return [start + rng.integers(0, length - 1)]
    ends = [start + length - CUT_FROM_END - 1]
    if scheme == "test_like_plus":
        longest = min(PREFIX_MAX, length - 1)
        ends += [start + p - 1 for p in rng.integers(PREFIX_MIN, longest + 1, size=RANDOM_CUTOFFS)]
    return ends


def make_cutoffs(df, n_random=RANDOM_CUTOFFS, seed=SEED):
    """Validation prefix lengths per sequence, as a table (used by the EDA and the cleaning tests).

    kind 'test_like' is prefix = L - 30; kind 'random_in_range' is uniform in [90, min(220, L-1)].
    A prefix of length p observes events 0..p-1 and asks for event p.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for sid, length in df.groupby(SEQ_ID, sort=True).size().items():
        rows.append((sid, int(length - CUT_FROM_END), "test_like"))
        longest = min(PREFIX_MAX, length - 1)
        if longest >= PREFIX_MIN:
            rows += [(sid, int(p), "random_in_range") for p in rng.integers(PREFIX_MIN, longest + 1, size=n_random)]
    return pd.DataFrame(rows, columns=[SEQ_ID, "prefix_len", "kind"])


def truncate(df, cutoffs):
    """(prefix rows, labels): one prefix per cutoff row, numbered by `cut_id`."""
    by_sequence = dict(tuple(df.groupby(SEQ_ID, sort=False)))
    pieces, labels = [], []
    for cut_id, (sid, length) in enumerate(cutoffs[[SEQ_ID, "prefix_len"]].itertuples(index=False)):
        sequence = by_sequence[sid]
        pieces.append(sequence.iloc[:length].assign(cut_id=cut_id))
        labels.append((cut_id, sid, length, sequence[EVENT].iloc[length]))
    return (pd.concat(pieces, ignore_index=True),
            pd.DataFrame(labels, columns=["cut_id", SEQ_ID, "prefix_len", "next_event"]))
