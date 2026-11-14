"""Train-fitted, causal cleaning for EventFlow rows (rules from AUDIT.md).

* Anything learned from data (medians, IQRs, fill values) is fitted on the TRAINING
  part of a split only, via ``Cleaner.fit``.
* Every per-row output is causal: it only uses rows at or before that row in the same
  sequence, so a prefix can be cleaned without seeing its future (tests/test_cleaning.py).

Typical use::

    from eventflow.data import load_train
    from eventflow.splits import make_folds, make_cutoffs
    from eventflow.cleaning import Cleaner

    train = load_train()
    folds = make_folds(train)
    cleaner = Cleaner().fit(train[train.sequence_id.isin(fit_ids)])
    clean = cleaner.transform(train)
"""
import numpy as np
import pandas as pd

from .data import EVENT, IDX, SEQ_ID, TIME
from .splits import BURN_IN, CUT_FROM_END, PREFIX_MAX, PREFIX_MIN

SENSORS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading", "vibration_probe_b",
    "pressure_reading", "power_draw", "coolant_flow", "control_signal", "ambient_index",
    "efficiency_estimate", "acoustic_level", "telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4",
]

# Audit: eta^2 with current AND next event = 0.0000, |rho| with every other sensor < 0.02.
NOISE_SENSORS = ["telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4"]
# Audit: subsystem is a deterministic relabelling of event_type (Cramer's V = 1.000, H(subsystem|event) = 0).
REDUNDANT_COLUMNS = ["subsystem"]
# Audit: operator_group is uniform (chi2 p = 0.74) and independent of events (V = 0.004); shift_code V = 0.027.
# Both add <= 0 nats over the current event. Kept available, but excluded from DEFAULT model features.
LOW_SIGNAL_CONTEXT = ["operator_group", "shift_code"]
# Audit: two noisy readings of the same quantity (rho 0.65 / 0.81), missing independently.
PROBE_PAIRS = {"temperature": ("temperature_reading", "temp_probe_b"),
               "vibration": ("vibration_reading", "vibration_probe_b")}

SPIKE_Z = 6.0            # robust-z threshold; audit: spikes are single-sensor, isolated, event-independent
GAP_FLOOR, GAP_CEIL = 0.05, 7.5   # audit: inter-event gaps are clipped to exactly these bounds


class Cleaner:
    """Train-fitted, causal cleaning for EventFlow rows.

    transform() returns a new frame with:
      * spikes (|robust z| > 6, using TRAIN medians/IQRs) set to NaN, plus `n_spikes` per row
      * `<sensor>_missing` masks (taken before any filling)
      * fused probes `temperature_fused`, `vibration_fused` (nan-mean of the pair) and
        `<name>_probe_gap` = |a - b| (a disagreement / faulty-probe signal)
      * causal forward-fill inside each sequence, then TRAIN median for the first rows
      * `steps_since_valid_<sensor>` (how stale the forward-filled value is)
      * gap features: `dt`, `log_dt`, `gap_at_floor`, `gap_at_ceiling`
      * `burn_in` flag for the first 30 events
    Negative values in coolant_flow / efficiency_estimate / acoustic_level are deliberately KEPT:
    the audit shows they are event-linked signal (e.g. 45.9% of COOLING_FAULT rows), not errors.
    """

    def __init__(self, sensors=None, drop_noise=True, spike_z=SPIKE_Z):
        self.sensors = list(sensors or SENSORS)
        self.drop_noise = drop_noise
        self.spike_z = spike_z

    def fit(self, train_df):
        x = train_df[self.sensors]
        self.median_ = x.median()
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        self.scale_ = (q3 - q1) / 1.349
        clean = x.where(((x - self.median_) / self.scale_).abs() <= self.spike_z)
        self.fill_ = clean.median()
        self.clip_lo_, self.clip_hi_ = clean.quantile(0.001), clean.quantile(0.999)
        return self

    def transform(self, df):
        if not hasattr(self, "median_"):
            raise RuntimeError("Call fit() on the training split first.")
        out = df.sort_values([SEQ_ID, IDX], kind="stable").reset_index(drop=True).copy()
        sens = [s for s in self.sensors if s in out.columns]
        x = out[sens]

        missing = x.isna()
        spikes = ((x - self.median_[sens]) / self.scale_[sens]).abs() > self.spike_z
        x = x.mask(spikes)
        out["n_spikes"] = spikes.sum(axis=1).astype(np.int8)
        out["n_missing"] = missing.sum(axis=1).astype(np.int8)
        for s in sens:
            out[f"{s}_missing"] = missing[s].astype(np.int8)

        for name, (a, b) in PROBE_PAIRS.items():
            if a in x and b in x:
                out[f"{name}_fused"] = x[[a, b]].mean(axis=1)          # nan-mean: each probe fills the other's gaps
                out[f"{name}_probe_gap"] = (x[a] - x[b]).abs()

        g = x.groupby(out[SEQ_ID], sort=False)
        filled = g.ffill()
        valid = x.notna()
        for s in sens:
            idx = pd.Series(np.where(valid[s], np.arange(len(out)), np.nan))
            last = idx.groupby(out[SEQ_ID].to_numpy()).ffill().to_numpy()
            out[f"steps_since_valid_{s}"] = np.where(np.isnan(last), 99, np.arange(len(out)) - last).astype(np.int16)
        filled = filled.fillna(self.fill_[sens])
        out[sens] = filled.clip(self.clip_lo_[sens], self.clip_hi_[sens], axis=1)
        for name, (a, b) in PROBE_PAIRS.items():
            col = f"{name}_fused"
            if col in out:
                train_fill = float((self.fill_[a] + self.fill_[b]) / 2)      # fitted on train, never on the frame itself
                out[col] = out[col].groupby(out[SEQ_ID]).ffill().fillna(train_fill)
                out[f"{name}_probe_gap"] = out[f"{name}_probe_gap"].groupby(out[SEQ_ID]).ffill().fillna(0.0)

        t = out[TIME].to_numpy(float)
        first = out[IDX].to_numpy() == 0
        dt = np.r_[np.nan, np.diff(t)]
        dt[first] = t[first]                      # first gap measured from time 0
        out["dt"] = dt
        out["log_dt"] = np.log(dt)
        out["gap_at_floor"] = np.isclose(dt, GAP_FLOOR).astype(np.int8)
        out["gap_at_ceiling"] = np.isclose(dt, GAP_CEIL).astype(np.int8)
        out["burn_in"] = (out[IDX] < BURN_IN).astype(np.int8)

        drop = [c for c in REDUNDANT_COLUMNS if c in out]
        if self.drop_noise:
            drop += [c for c in NOISE_SENSORS if c in out]
            drop += [c for c in out.columns if any(c.endswith(n) or c == f"{n}_missing" for n in NOISE_SENSORS)]
        return out.drop(columns=sorted(set(drop)))


def validate_raw(df, is_test=False):
    """Hard checks that should never fail on the delivered data. Raises on violation."""
    problems = []
    if df.duplicated([SEQ_ID, IDX]).any():
        problems.append("duplicate (sequence_id, event_index)")
    pos = df.groupby(SEQ_ID).cumcount().to_numpy()
    if not np.array_equal(pos, df[IDX].to_numpy()):
        problems.append("event_index is not 0..L-1 contiguous in every sequence")
    dt = df.groupby(SEQ_ID)[TIME].diff()
    if (dt <= 0).any():
        problems.append("timestamps not strictly increasing within a sequence")
    if df[EVENT].isna().any():
        problems.append("missing event_type")
    L = df.groupby(SEQ_ID).size()
    lo, hi = (PREFIX_MIN, PREFIX_MAX) if is_test else (PREFIX_MIN + CUT_FROM_END, PREFIX_MAX + CUT_FROM_END)
    if L.min() < lo or L.max() > hi:
        problems.append(f"sequence lengths outside [{lo}, {hi}]: {L.min()}-{L.max()}")
    if problems:
        raise ValueError("; ".join(problems))
    return True
