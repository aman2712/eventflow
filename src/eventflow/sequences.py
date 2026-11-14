"""Sequence arrays for the deep models: one padded row per machine.

A deep sequence model reads a whole machine history and predicts the next event at every
position, so one pass trains on all of a sequence's targets. `SequenceEncoder` turns a cleaned
table (cleaning.Cleaner output) into a `SequenceData`:

  events  (n_seq, L)     int64    event code + 1 at each position, 0 on padding
  inputs  (n_seq, L, C)  float32  per-step numeric channels (CHANNELS), 0 on padding
  static  (n_seq, 2)     int64    device_family and firmware_channel codes, 0 if unseen in training
  length  (n_seq,)       int64

Every channel at a position uses only that position and earlier ones of the same machine
(tests/test_sequences.py). The only fitted statistics, sensor medians and IQRs and the static
vocabularies, come from training sequences via `fit`. `SequenceData.locate` maps row numbers of
the cleaned table to (sequence, position), which is how a model turns Fold.fit_rows and
Fold.val_rows into training targets and prediction points.

Choices follow AUDIT.md section 5: log gaps with floor/ceiling flags (step 9), sensors as robust
levels and as distance from the machine's own history (step 6), missing and spike counts (steps 3, 5).
"""
from dataclasses import dataclass

import numpy as np

from .data import EVENT
from .features import HIST_SENSORS, SequenceIndex, causal_zscore

LEVEL_CHANNELS = ["log_dt"] + HIST_SENSORS                       # robust-scaled with training statistics
ZSCORE_CHANNELS = [f"{c}_z" for c in HIST_SENSORS]               # relative to the machine's own past
RAW_CHANNELS = ["gap_at_floor", "gap_at_ceiling", "n_missing", "n_spikes", "severity"]
CHANNELS = LEVEL_CHANNELS + ZSCORE_CHANNELS + RAW_CHANNELS + ["position"]
STATIC_COLS = ["device_family", "firmware_channel"]
CLIP = 5.0               # scaled values beyond this are clipped, so no single reading dominates a gradient
POSITION_SCALE = 250.0   # longest training sequence


@dataclass
class SequenceData:
    events: np.ndarray
    inputs: np.ndarray
    static: np.ndarray
    length: np.ndarray
    row_sequence: np.ndarray    # sequence number of every row of the cleaned table
    row_position: np.ndarray    # position of every row inside its sequence

    def locate(self, rows):
        """(sequence numbers, positions) of the given row numbers of the cleaned table."""
        rows = np.asarray(rows)
        return self.row_sequence[rows], self.row_position[rows]


class SequenceEncoder:
    def __init__(self, classes):
        self.code = {c: i for i, c in enumerate(classes)}

    def fit(self, clean_train):
        levels = clean_train[LEVEL_CHANNELS]
        self.median_ = levels.median().to_numpy()
        iqr = (levels.quantile(0.75) - levels.quantile(0.25)).to_numpy()
        self.scale_ = np.where(iqr > 0, iqr, 1.0)
        self.vocab_ = {c: {v: i + 1 for i, v in enumerate(sorted(clean_train[c].unique()))} for c in STATIC_COLS}
        return self

    def transform(self, clean):
        if not hasattr(self, "median_"):
            raise RuntimeError("Call fit() on the training sequences first.")
        idx = SequenceIndex(clean)
        n_seq, longest = len(idx.starts), int(idx.lengths.max())
        row_sequence = np.repeat(np.arange(n_seq), idx.lengths)

        events = np.zeros((n_seq, longest), np.int64)
        events[row_sequence, idx.pos] = self._event_codes(clean) + 1
        inputs = np.zeros((n_seq, longest, len(CHANNELS)), np.float32)
        inputs[row_sequence, idx.pos] = self._channels(clean, idx)
        first_rows = clean.iloc[idx.starts]
        static = np.stack([first_rows[c].map(self.vocab_[c]).fillna(0).to_numpy(np.int64) for c in STATIC_COLS], 1)
        return SequenceData(events, inputs, static, idx.lengths.astype(np.int64), row_sequence, idx.pos)

    def _event_codes(self, clean):
        codes = clean[EVENT].map(self.code)
        if codes.isna().any():
            raise ValueError(f"unknown event types: {sorted(clean.loc[codes.isna(), EVENT].unique())}")
        return codes.to_numpy(np.int64)

    def _channels(self, clean, idx):
        levels = (clean[LEVEL_CHANNELS].to_numpy(float) - self.median_) / self.scale_
        zscores = np.column_stack([causal_zscore(idx, clean[c].to_numpy(float)) for c in HIST_SENSORS])
        raw = clean[RAW_CHANNELS].to_numpy(float)
        position = (idx.pos / POSITION_SCALE)[:, None]
        scaled = np.clip(np.nan_to_num(np.hstack([levels, zscores]), nan=0.0), -CLIP, CLIP)
        return np.hstack([scaled, raw, position]).astype(np.float32)
