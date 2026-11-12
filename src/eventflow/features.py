"""Feature engineering. Anything learned from data is fitted on the training split only.

`build_history_features` turns a cleaned event table (output of cleaning.Cleaner) into one
feature row per event, describing the history up to and including that event. Every feature
is causal (uses only rows at or before the current row of the same sequence), so a row can be
used as a prediction point for "what comes next" without leaking the future.

Feature groups (names are used for ablations, see GROUPS):
  current   : current event, row context columns, current sensor readings, spike/missing counts
  lags      : the previous 4 events
  counts    : share of each event type in the last 5 / 20 / 50 events and so far
  recency   : events and time since each event type last occurred, current run length
  time      : log gap into the current event, mean gap over last 10 / 50, burst ratio, position, elapsed
  sensor_hist: per informative sensor: change since last event, rolling mean (5), deviation from
              rolling mean (20), within-sequence causal z-score
"""
import numpy as np
import pandas as pd

from .data import EVENT, IDX, SEQ_ID, TIME

# Informative sensors (AUDIT.md section 3a: eta^2 with next event > 0.015), using fused probes.
HIST_SENSORS = ["vibration_fused", "temperature_fused", "coolant_flow", "efficiency_estimate",
                "control_signal", "power_draw", "load_reading", "pressure_reading"]
CONTEXT_COLS = ["severity", "device_family", "firmware_channel"]   # operator_group/shift_code: no signal (AUDIT 3b)
CATEGORICAL = {"cur_event", "lag1_event", "lag2_event", "lag3_event", "lag4_event", "device_family", "firmware_channel"}


def event_vocabulary(train_df):
    """Sorted event classes, fitted on training data."""
    return sorted(train_df[EVENT].unique())


def _abbrev(c):
    return "".join(w[:4] for w in c.split("_"))[:10]


class _Seq:
    """Index helpers for row-wise causal computations on a (sequence, index)-sorted frame."""

    def __init__(self, df):
        s = df[SEQ_ID].to_numpy()
        self.n = len(s)
        self.starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
        self.lengths = np.diff(np.r_[self.starts, self.n])
        self.start = np.repeat(self.starts, self.lengths)
        self.pos = np.arange(self.n) - self.start
        self.seq = s

    def lag(self, a, j, fill=np.nan):
        a = np.asarray(a, float)
        out = np.full(self.n, fill)
        if j == 0:
            return a.copy()
        out[j:] = a[:-j]
        out[self.pos < j] = fill
        return out

    def window_sum(self, a, W):
        """Sum of a over the last W rows (inclusive) within the sequence; a may be 2-D."""
        a = np.asarray(a, float)
        C = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])
        lo = np.maximum(self.start, np.arange(self.n) - W + 1)
        return C[np.arange(self.n) + 1] - C[lo], (np.arange(self.n) + 1 - lo)

    def cumsum(self, a):
        a = np.asarray(a, float)
        cs = np.cumsum(a, axis=0)
        before = np.zeros((len(self.starts),) + cs.shape[1:])
        before[1:] = cs[self.starts[1:] - 1]
        return cs - np.repeat(before, self.lengths, axis=0)


def build_history_features(clean_df, classes, rows=None):
    """Feature frame for the given row indices (default: all rows). clean_df must be sorted by (sequence, index)."""
    S = _Seq(clean_df)
    rows = np.arange(S.n) if rows is None else np.asarray(rows)
    K = len(classes)
    c2i = {c: i for i, c in enumerate(classes)}
    ev = clean_df[EVENT].map(c2i).to_numpy().astype(float)
    t = clean_df[TIME].to_numpy(float)
    F, G = {}, {}

    def add(name, arr, group):
        F[name] = np.asarray(arr, np.float32)[rows]
        G[name] = group

    # current row
    add("cur_event", ev, "current")
    for c in CONTEXT_COLS:
        if c in clean_df:
            v = clean_df[c]
            add(c, v if pd.api.types.is_numeric_dtype(v) else pd.Series(pd.Categorical(v).codes), "current")
    for c in HIST_SENSORS:
        add(c, clean_df[c].to_numpy(float), "current")
    for c in ["n_spikes", "n_missing", "temperature_probe_gap", "vibration_probe_gap"]:
        if c in clean_df:
            add(c, clean_df[c].to_numpy(float), "current")
    # lags
    for j in range(1, 5):
        add(f"lag{j}_event", S.lag(ev, j), "lags")
    # counts
    onehot = np.eye(K)[ev.astype(int)]
    for W in (5, 20, 50):
        cnt, span = S.window_sum(onehot, W)
        for k in range(K):
            add(f"frac_{_abbrev(classes[k])}_last{W}", cnt[:, k] / span, "counts")
    so_far = S.cumsum(onehot) / (S.pos + 1)[:, None]
    for k in range(K):
        add(f"frac_{_abbrev(classes[k])}_sofar", so_far[:, k], "counts")
    # recency
    idx = np.arange(S.n, dtype=float)
    for k in range(K):
        last = pd.Series(np.where(ev == k, idx, np.nan)).groupby(S.seq).ffill().to_numpy()
        add(f"since_{_abbrev(classes[k])}", np.where(np.isnan(last), 999.0, idx - last), "recency")
        li = np.nan_to_num(last).astype(int)
        add(f"tsince_{_abbrev(classes[k])}", np.where(np.isnan(last), np.nan, t - t[li]), "recency")
    change = np.r_[True, (ev[1:] != ev[:-1]) | (S.pos[1:] == 0)]
    run_start = pd.Series(np.where(change, idx, np.nan)).ffill().to_numpy()
    add("run_length", idx - run_start + 1, "recency")
    # time
    dt = clean_df["dt"].to_numpy(float) if "dt" in clean_df else np.r_[np.nan, np.diff(t)]
    g10, n10 = S.window_sum(np.nan_to_num(dt), 10)
    g50, n50 = S.window_sum(np.nan_to_num(dt), 50)
    add("log_dt", np.log(dt), "time")
    add("log_mean_gap10", np.log(g10 / n10), "time")
    add("log_mean_gap50", np.log(g50 / n50), "time")
    add("burst_ratio", (g10 / n10) / (g50 / n50), "time")
    add("position", S.pos, "time")
    add("elapsed", t - t[S.start], "time")
    for c in ["gap_at_floor", "gap_at_ceiling"]:
        if c in clean_df:
            add(c, clean_df[c].to_numpy(float), "time")
    # sensor history
    for c in HIST_SENSORS:
        x = clean_df[c].to_numpy(float)
        s5, n5 = S.window_sum(x, 5)
        s20, n20 = S.window_sum(x, 20)
        add(f"{c}_delta1", x - S.lag(x, 1), "sensor_hist")
        add(f"{c}_rm5", s5 / n5, "sensor_hist")
        add(f"{c}_dev_rm20", x - s20 / n20, "sensor_hist")
        sx, sx2, cnt = S.lag(S.cumsum(x), 1, 0.0), S.lag(S.cumsum(x * x), 1, 0.0), S.pos.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = sx / cnt
            sd = np.sqrt(np.maximum(sx2 / cnt - mu ** 2, 0))
            z = np.where(cnt >= 5, (x - mu) / (sd + 1e-6), np.nan)
        add(f"{c}_z", z, "sensor_hist")
    X = pd.DataFrame(F)
    X.attrs["groups"] = G
    return X


GROUPS = ["current", "lags", "counts", "recency", "time", "sensor_hist"]


def columns_for(X, groups):
    G = X.attrs["groups"]
    return [c for c in X.columns if G[c] in groups]
