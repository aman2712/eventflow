"""Cleaning that is fitted on training sequences only and never looks ahead.

Two rules hold for every output column:
* anything learned from data (medians, spreads, fill values, clip bounds) comes from `Cleaner.fit`,
  which is given only the training sequences of a split;
* a row's cleaned values depend only on that row and earlier rows of the same sequence, so a prefix
  cleans exactly like the start of its full sequence (tests/test_cleaning.py).

The column choices come from the data audit (notebooks/02_data_audit.ipynb):
* telemetry_ch_1-4 carry no signal (eta-squared with the current and next event is 0.0000) and are dropped;
* subsystem is a relabelling of event_type (Cramer's V = 1.000) and is dropped;
* operator_group and shift_code add nothing over the current event; they are kept in the table but
  are not default model inputs;
* sensor spikes are isolated single-sensor jumps unrelated to the events, so they become missing values;
* negative coolant_flow, efficiency_estimate and acoustic_level readings are kept: they go with
  particular events (45.9% of COOLING_FAULT rows) and are signal, not errors;
* inter-event gaps are clipped by the simulator at exactly 0.05 and 7.5, so hitting a bound is a flag.
"""
import numpy as np
import pandas as pd

from .data import IDX, SEQ_ID, TIME
from .splits import BURN_IN

SENSORS = [
    "load_reading", "temperature_reading", "temp_probe_b", "vibration_reading", "vibration_probe_b",
    "pressure_reading", "power_draw", "coolant_flow", "control_signal", "ambient_index",
    "efficiency_estimate", "acoustic_level", "telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4",
]
NOISE_SENSORS = ["telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4"]
REDUNDANT_COLUMNS = ["subsystem"]
# Two noisy probes of the same quantity (correlation 0.65 and 0.81) that go missing independently.
PROBE_PAIRS = {"temperature": ("temperature_reading", "temp_probe_b"),
               "vibration": ("vibration_reading", "vibration_probe_b")}

SPIKE_Z = 6.0                     # a reading this many robust standard deviations out is a spike
GAP_FLOOR, GAP_CEIL = 0.05, 7.5
NEVER_VALID = 99                  # steps_since_valid_* before a sensor's first valid reading


class Cleaner:
    """Fit on training sequences, then transform any table of sequences.

    transform() returns a new table, sorted by sequence and index, with:
      * spikes (|robust z| > spike_z) set to missing, and per-row `n_spikes`, `n_missing`
      * `<sensor>_missing` masks, taken before any filling
      * fused probes `temperature_fused`, `vibration_fused` (mean of the pair) and
        `<name>_probe_gap` = |a - b|, a sign of a faulty probe
      * every sensor forward-filled within its sequence, then filled with the training median and
        clipped to the training 0.1%-99.9% range
      * `steps_since_valid_<sensor>`: how stale each forward-filled value is
      * gap features `dt`, `log_dt`, `gap_at_floor`, `gap_at_ceiling`, and a `burn_in` flag
    spike_z=inf turns spike handling off; drop_noise=False keeps the noise sensors (ablations).
    """

    def __init__(self, drop_noise=True, spike_z=SPIKE_Z):
        self.drop_noise = drop_noise
        self.spike_z = spike_z

    def fit(self, train_df):
        x = train_df[SENSORS]
        self.median_ = x.median()
        self.scale_ = (x.quantile(0.75) - x.quantile(0.25)) / 1.349
        clean = x.where(self._robust_z(x).abs() <= self.spike_z)
        self.fill_ = clean.median()
        self.clip_lo_, self.clip_hi_ = clean.quantile(0.001), clean.quantile(0.999)
        return self

    def transform(self, df):
        if not hasattr(self, "median_"):
            raise RuntimeError("call fit() on the training sequences first")
        out = df.sort_values([SEQ_ID, IDX], kind="stable").reset_index(drop=True).copy()
        sensors = [s for s in SENSORS if s in out.columns]
        x = out[sensors]
        missing = x.isna()
        spikes = self._robust_z(x).abs() > self.spike_z
        x = x.mask(spikes)
        out["n_spikes"] = spikes.sum(axis=1).astype(np.int8)
        out["n_missing"] = missing.sum(axis=1).astype(np.int8)
        for s in sensors:
            out[f"{s}_missing"] = missing[s].astype(np.int8)
        self._add_probe_fusion(out, x)
        self._add_staleness(out, x, sensors)
        filled = x.groupby(out[SEQ_ID], sort=False).ffill().fillna(self.fill_[sensors])
        out[sensors] = filled.clip(self.clip_lo_[sensors], self.clip_hi_[sensors], axis=1)
        self._fill_probe_fusion(out)
        self._add_gaps(out)
        return out.drop(columns=self._dropped_columns(out))

    def _robust_z(self, x):
        return (x - self.median_[x.columns]) / self.scale_[x.columns]

    @staticmethod
    def _add_probe_fusion(out, x):
        for name, (a, b) in PROBE_PAIRS.items():
            if a in x and b in x:
                out[f"{name}_fused"] = x[[a, b]].mean(axis=1)        # each probe fills the other's gaps
                out[f"{name}_probe_gap"] = (x[a] - x[b]).abs()

    def _fill_probe_fusion(self, out):
        for name, (a, b) in PROBE_PAIRS.items():
            fused = f"{name}_fused"
            if fused in out:
                train_fill = float((self.fill_[a] + self.fill_[b]) / 2)
                out[fused] = out[fused].groupby(out[SEQ_ID]).ffill().fillna(train_fill)
                gap = f"{name}_probe_gap"
                out[gap] = out[gap].groupby(out[SEQ_ID]).ffill().fillna(0.0)

    @staticmethod
    def _add_staleness(out, x, sensors):
        row = np.arange(len(out))
        for s in sensors:
            valid_row = pd.Series(np.where(x[s].notna(), row, np.nan))
            last_valid = valid_row.groupby(out[SEQ_ID].to_numpy()).ffill().to_numpy()
            out[f"steps_since_valid_{s}"] = np.where(np.isnan(last_valid), NEVER_VALID, row - last_valid).astype(np.int16)

    @staticmethod
    def _add_gaps(out):
        t = out[TIME].to_numpy(float)
        first = out[IDX].to_numpy() == 0
        dt = np.r_[np.nan, np.diff(t)]
        dt[first] = t[first]                                          # the first gap is measured from time 0
        out["dt"] = dt
        out["log_dt"] = np.log(dt)
        out["gap_at_floor"] = np.isclose(dt, GAP_FLOOR).astype(np.int8)
        out["gap_at_ceiling"] = np.isclose(dt, GAP_CEIL).astype(np.int8)
        out["burn_in"] = (out[IDX] < BURN_IN).astype(np.int8)

    def _dropped_columns(self, out):
        drop = {c for c in REDUNDANT_COLUMNS if c in out}
        if self.drop_noise:
            drop |= {c for c in out.columns if any(c == n or c.endswith(n) or c == f"{n}_missing" for n in NOISE_SENSORS)}
        return sorted(drop)
