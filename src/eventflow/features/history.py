"""History features for the classical models: one row per event, describing that event's past.

`build_history_features` turns a cleaned table (cleaning.Cleaner) into one feature row per event.
Every column uses only rows at or before its event in the same sequence, so any row can serve as
the prediction point for "what comes next" (tests/test_features.py deletes the future and checks
that nothing changes). Nothing here is fitted, so nothing can leak across folds.

Columns come in named groups, so experiments switch whole groups on and off:

  current          current event, context columns, current sensor readings, spike and missing counts
  lags             the previous 4 events
  counts           share of each event type in the last 5 / 20 / 50 events and so far
  decay            fading event counts: a past event weighs half as much every 2 / 8 / 32 events
  recency          events and time since each event type last occurred, current run length
  transitions      this machine's own habit: where its past transitions out of the current event went
  time             log gap, mean gaps over the last 10 / 50 events, burst ratio, position, elapsed time
  sensor_change    per informative sensor: change since the last event, mean of the last 5 readings
  sensor_baseline  per informative sensor: distance from its last-20 mean and from the machine's own history
  sensor_trend     per informative sensor: slope and spread over the last 10 readings
  audit_dropped    the columns cleaning removes; only for the test that adds them back, never a default
"""
import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ..data import EVENT, SEQ_ID, TIME

# Sensors whose reading says something about the next event (eta-squared > 0.015), probes fused.
HIST_SENSORS = ["vibration_fused", "temperature_fused", "coolant_flow", "efficiency_estimate",
                "control_signal", "power_draw", "load_reading", "pressure_reading"]
CONTEXT_COLS = ["severity", "device_family", "firmware_channel"]
AUDIT_DROPPED_COLS = ["telemetry_ch_1", "telemetry_ch_2", "telemetry_ch_3", "telemetry_ch_4",
                      "operator_group", "shift_code"]
CATEGORICAL = {"cur_event", "lag1_event", "lag2_event", "lag3_event", "lag4_event",
               "device_family", "firmware_channel", "operator_group"}

LAGS = 4
COUNT_WINDOWS = (5, 20, 50)
DECAY_HALF_LIVES = (2, 8, 32)
TREND_WINDOW = 10
MIN_HISTORY_FOR_ZSCORE = 5
NEVER_SEEN = 999.0


def event_vocabulary(train_df):
    """Sorted event classes, fitted on training data."""
    return sorted(train_df[EVENT].unique())


def short_name(event_name):
    """A compact column-name form of an event type, e.g. COOLING_ACTIVATED -> COOLACTI."""
    return "".join(word[:4] for word in event_name.split("_"))[:10]


class SequenceIndex:
    """Row-wise causal arithmetic on a frame sorted by (sequence, index): every result for a row
    uses only that row and earlier rows of the same sequence."""

    def __init__(self, df):
        s = df[SEQ_ID].to_numpy()
        self.n = len(s)
        self.id = s
        self.starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
        self.lengths = np.diff(np.r_[self.starts, self.n])
        self.start = np.repeat(self.starts, self.lengths)
        self.pos = np.arange(self.n) - self.start

    def lag(self, a, steps, fill=np.nan):
        a = np.asarray(a, float)
        if steps == 0:
            return a.copy()
        out = np.full(self.n, fill)
        out[steps:] = a[:-steps]
        out[self.pos < steps] = fill
        return out

    def window_sum(self, a, window):
        """(sum over the last `window` rows including this one, number of rows summed); a may be 2-D."""
        a = np.asarray(a, float)
        total = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
        lo = np.maximum(self.start, np.arange(self.n) - window + 1)
        return total[np.arange(self.n) + 1] - total[lo], np.arange(self.n) + 1 - lo

    def cumsum(self, a):
        a = np.asarray(a, float)
        total = np.cumsum(a, axis=0)
        before = np.zeros((len(self.starts),) + total.shape[1:])
        before[1:] = total[self.starts[1:] - 1]
        return total - np.repeat(before, self.lengths, axis=0)

    def decayed_sum(self, a, factor):
        """c[t] = factor * c[t-1] + a[t], restarting at every sequence start; a may be 2-D."""
        a = np.asarray(a, float)
        running = lfilter([1.0], [1.0, -factor], a, axis=0)
        carried = np.zeros((len(self.starts),) + running.shape[1:])
        carried[1:] = running[self.starts[1:] - 1]
        weight = factor ** (self.pos + 1.0)
        return running - weight.reshape((-1,) + (1,) * (a.ndim - 1)) * np.repeat(carried, self.lengths, axis=0)

    def last_index_where(self, mask):
        """Row number of the latest row at or before each row where `mask` holds (NaN if none)."""
        rows = pd.Series(np.where(mask, np.arange(self.n, dtype=float), np.nan))
        return rows.groupby(self.id).ffill().to_numpy()


def causal_zscore(seq, x, min_history=MIN_HISTORY_FOR_ZSCORE):
    """Distance of each reading from the mean of the earlier readings of the same machine, in
    standard deviations of those readings. NaN until `min_history` earlier readings exist."""
    earlier_sum = seq.lag(seq.cumsum(x), 1, 0.0)
    earlier_sq = seq.lag(seq.cumsum(x * x), 1, 0.0)
    count = seq.pos.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = earlier_sum / count
        sd = np.sqrt(np.maximum(earlier_sq / count - mean ** 2, 0))
        return np.where(count >= min_history, (x - mean) / (sd + 1e-6), np.nan)


class _History:
    """The inputs every group builder reads."""

    def __init__(self, clean_df, classes):
        self.df = clean_df
        self.seq = SequenceIndex(clean_df)
        self.classes = list(classes)
        self.k = len(classes)
        self.ev = clean_df[EVENT].map({c: i for i, c in enumerate(classes)}).to_numpy().astype(float)
        self.onehot = np.eye(self.k)[self.ev.astype(int)]
        self.t = clean_df[TIME].to_numpy(float)
        self.dt = clean_df["dt"].to_numpy(float) if "dt" in clean_df else np.r_[np.nan, np.diff(self.t)]

    def per_class(self, prefix, suffix=""):
        return [f"{prefix}_{short_name(c)}{suffix}" for c in self.classes]

    def column(self, name):
        values = self.df[name]
        if pd.api.types.is_numeric_dtype(values):
            return values.to_numpy(float)
        return pd.Categorical(values).codes.astype(float)


def _current(h):
    out = {"cur_event": h.ev}
    present = [c for c in CONTEXT_COLS + HIST_SENSORS + ["n_spikes", "n_missing",
               "temperature_probe_gap", "vibration_probe_gap"] if c in h.df]
    out.update({c: h.column(c) for c in present})
    return out


def _lags(h):
    return {f"lag{j}_event": h.seq.lag(h.ev, j) for j in range(1, LAGS + 1)}


def _counts(h):
    out = {}
    for window in COUNT_WINDOWS:
        count, span = h.seq.window_sum(h.onehot, window)
        out.update(zip(h.per_class("frac", f"_last{window}"), (count / span[:, None]).T))
    so_far = h.seq.cumsum(h.onehot) / (h.seq.pos + 1)[:, None]
    out.update(zip(h.per_class("frac", "_sofar"), so_far.T))
    return out


def _decay(h):
    out = {}
    for half_life in DECAY_HALF_LIVES:
        fading = h.seq.decayed_sum(h.onehot, 0.5 ** (1.0 / half_life))
        out.update(zip(h.per_class("decay", f"_h{half_life}"), fading.T))
    return out


def _recency(h):
    out = {}
    idx = np.arange(h.seq.n, dtype=float)
    for k, (since, tsince) in enumerate(zip(h.per_class("since"), h.per_class("tsince"))):
        last = h.seq.last_index_where(h.ev == k)
        seen = ~np.isnan(last)
        out[since] = np.where(seen, idx - last, NEVER_SEEN)
        out[tsince] = np.where(seen, h.t - h.t[np.nan_to_num(last).astype(int)], np.nan)
    run_start = h.seq.last_index_where(np.r_[True, h.ev[1:] != h.ev[:-1]] | (h.seq.pos == 0))
    out["run_length"] = idx - run_start + 1
    return out


def _transitions(h):
    """Share of this machine's past transitions out of the current event that went to each event
    type (NaN before the first such transition), plus how many there were."""
    previous = h.seq.lag(h.ev, 1, fill=-1)
    share = np.full((h.seq.n, h.k), np.nan)
    total = np.zeros(h.seq.n)
    for event in range(h.k):
        counts = h.seq.cumsum(h.onehot * (previous == event)[:, None])
        here = h.ev == event
        total[here] = counts[here].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            share[here] = np.where(total[here, None] > 0, counts[here] / total[here, None], np.nan)
    out = dict(zip(h.per_class("trans"), share.T))
    out["trans_n"] = total
    return out


def _time(h):
    gaps = np.nan_to_num(h.dt)
    sum10, n10 = h.seq.window_sum(gaps, 10)
    sum50, n50 = h.seq.window_sum(gaps, 50)
    out = {
        "log_dt": np.log(h.dt),
        "log_mean_gap10": np.log(sum10 / n10),
        "log_mean_gap50": np.log(sum50 / n50),
        "burst_ratio": (sum10 / n10) / (sum50 / n50),
        "position": h.seq.pos,
        "elapsed": h.t - h.t[h.seq.start],
    }
    out.update({c: h.column(c) for c in ["gap_at_floor", "gap_at_ceiling"] if c in h.df})
    return out


def _sensor_change(h):
    out = {}
    for c in HIST_SENSORS:
        x = h.column(c)
        total5, n5 = h.seq.window_sum(x, 5)
        out[f"{c}_delta1"] = x - h.seq.lag(x, 1)
        out[f"{c}_rm5"] = total5 / n5
    return out


def _sensor_baseline(h):
    out = {}
    for c in HIST_SENSORS:
        x = h.column(c)
        total20, n20 = h.seq.window_sum(x, 20)
        out[f"{c}_dev_rm20"] = x - total20 / n20
        out[f"{c}_z"] = causal_zscore(h.seq, x)
    return out


def _sensor_trend(h):
    """Least-squares slope of each sensor against position, and its spread, over the last readings."""
    out = {}
    p = h.seq.pos.astype(float)
    sum_p, n = h.seq.window_sum(p, TREND_WINDOW)
    sum_pp, _ = h.seq.window_sum(p * p, TREND_WINDOW)
    for c in HIST_SENSORS:
        x = h.column(c)
        sum_x, _ = h.seq.window_sum(x, TREND_WINDOW)
        sum_px, _ = h.seq.window_sum(p * x, TREND_WINDOW)
        sum_xx, _ = h.seq.window_sum(x * x, TREND_WINDOW)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"{c}_slope{TREND_WINDOW}"] = (n * sum_px - sum_p * sum_x) / (n * sum_pp - sum_p ** 2)
        out[f"{c}_sd{TREND_WINDOW}"] = np.sqrt(np.maximum(sum_xx / n - (sum_x / n) ** 2, 0))
    return out


def _audit_dropped(h):
    return {c: h.column(c) for c in AUDIT_DROPPED_COLS if c in h.df}


_BUILDERS = {
    "current": _current, "lags": _lags, "counts": _counts, "decay": _decay, "recency": _recency,
    "transitions": _transitions, "time": _time, "sensor_change": _sensor_change,
    "sensor_baseline": _sensor_baseline, "sensor_trend": _sensor_trend, "audit_dropped": _audit_dropped,
}
AUDIT_DROPPED = "audit_dropped"
GROUPS = [g for g in _BUILDERS if g != AUDIT_DROPPED]     # every group a model may use by default


def build_history_features(clean_df, classes, rows=None, groups=None):
    """Feature frame for the given row numbers (default: all rows) and groups (default: all).

    clean_df must be sorted by (sequence, index). X.attrs["groups"] maps each column to its group.
    """
    h = _History(clean_df, classes)
    rows = np.arange(h.seq.n) if rows is None else np.asarray(rows)
    columns, group_of = {}, {}
    for group in groups or _BUILDERS:
        for name, values in _BUILDERS[group](h).items():
            columns[name] = np.asarray(values, np.float32)[rows]
            group_of[name] = group
    X = pd.DataFrame(columns)
    X.attrs["groups"] = group_of
    return X


def columns_for(X, groups):
    """Columns of X that belong to any of `groups`."""
    return [c for c in X.columns if X.attrs["groups"][c] in groups]
