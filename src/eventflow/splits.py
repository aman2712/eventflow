"""Validation splits: grouped by sequence_id, with prefix cutting (no future leakage).

Audit (notebooks/02_data_audit.ipynb, AUDIT.md):
* test prefixes are full sequences cut CUT_FROM_END = 30 events before the end (KS p = 0.78),
* the first BURN_IN = 30 events are a different regime the test never asks about,
* random cutoffs in [90, 220] have the same next-event mix as the test labels (chi2 p = 0.81).
"""
import numpy as np
import pandas as pd

from .data import EVENT, SEQ_ID

BURN_IN = 30
CUT_FROM_END = 30
PREFIX_MIN, PREFIX_MAX = 90, 220
SEED = 2210


def add_next_event(df):
    """Add `next_event` (NaN on the last row of each sequence)."""
    out = df.copy()
    out["next_event"] = out.groupby(SEQ_ID)[EVENT].shift(-1)
    return out


def make_folds(df, n_splits=5, seed=SEED):
    """Sequence-level folds (GroupKFold semantics, shuffled). Returns DataFrame[sequence_id, fold]."""
    ids = df[SEQ_ID].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    fold = np.empty(len(ids), int)
    fold[perm] = np.arange(len(ids)) % n_splits
    return pd.DataFrame({SEQ_ID: ids, "fold": fold})


def make_cutoffs(df, n_random=2, seed=SEED, cut_from_end=CUT_FROM_END, pmin=PREFIX_MIN, pmax=PREFIX_MAX):
    """Validation prefix lengths per sequence.

    kind == 'test_like'      : prefix = L - 30 (exactly how the test set was built)
    kind == 'random_in_range': extra cutoffs uniform in [90, min(220, L-1)] to cut variance;
                               the audit found their label mix matches the test labels (chi2 p = 0.81).
    A row with prefix_len p means: observe events 0..p-1, predict event p.
    """
    rng = np.random.default_rng(seed)
    L = df.groupby(SEQ_ID, sort=True).size()
    rows = []
    for sid, n in L.items():
        rows.append((sid, int(n - cut_from_end), "test_like"))
        hi = min(pmax, n - 1)
        if hi >= pmin:
            for p in rng.integers(pmin, hi + 1, size=n_random):
                rows.append((sid, int(p), "random_in_range"))
    return pd.DataFrame(rows, columns=[SEQ_ID, "prefix_len", "kind"])


def truncate(df, cutoffs):
    """Return (prefix rows, labels) for the given cutoffs (one prefix per cutoff row)."""
    pieces, labels = [], []
    g = dict(tuple(df.groupby(SEQ_ID, sort=False)))
    for k, (sid, p) in enumerate(cutoffs[[SEQ_ID, "prefix_len"]].itertuples(index=False)):
        s = g[sid]
        pre = s.iloc[:p].copy()
        pre["cut_id"] = k
        pieces.append(pre)
        labels.append((k, sid, p, s[EVENT].iloc[p]))
    return pd.concat(pieces, ignore_index=True), pd.DataFrame(labels, columns=["cut_id", SEQ_ID, "prefix_len", "next_event"])


# ---------------------------------------------------------------------------------------------
# Validation schemes compared in the validation-design study (python -m eventflow.validation_study)
SCHEMES = {
    "all_transitions": "every transition of each held-out sequence (the template notebook's split)",
    "random_any": "one cutoff per held-out sequence, uniform over the whole sequence",
    "test_like": "one cutoff per held-out sequence at prefix = L - 30 (how the test set was built)",
    "test_like_plus": "test_like plus two random cutoffs with prefix in [90, min(220, L-1)]",
}


def prediction_rows(df, val_ids, scheme, seed=SEED):
    """Row indices (into df, sorted by sequence/index) of the LAST OBSERVED event of each validation prefix.

    The target for a prediction row r is the event at r + 1. Only sequences in `val_ids` are used.
    """
    rng = np.random.default_rng(seed)
    s = df[SEQ_ID].to_numpy()
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(s)])
    keep = np.isin(s[starts], list(val_ids))
    out = []
    for st, L in zip(starts[keep], lengths[keep]):
        if scheme == "all_transitions":
            out.append(np.arange(st, st + L - 1))
        elif scheme == "random_any":
            out.append([st + rng.integers(0, L - 1)])
        elif scheme in ("test_like", "test_like_plus"):
            rows = [st + L - CUT_FROM_END - 1]
            if scheme == "test_like_plus":
                hi = min(PREFIX_MAX, L - 1)
                rows += [st + p - 1 for p in rng.integers(PREFIX_MIN, hi + 1, size=2)]
            out.append(rows)
        else:
            raise ValueError(f"unknown scheme {scheme!r}; choose from {list(SCHEMES)}")
    return np.concatenate([np.asarray(r, int) for r in out])
