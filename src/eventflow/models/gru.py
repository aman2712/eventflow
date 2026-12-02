"""GRU sequence model: reads a machine's whole history and predicts the next event at every step.

Inputs per position come from sequences.SequenceEncoder (event code, robust-scaled sensors,
sensors relative to the machine's own past, log gap, missing/spike counts, severity, position)
plus the two static codes. A unidirectional GRU's output at position p depends only on
positions <= p, so the prediction for a validation prefix never sees its future.

Training targets are exactly the runner's fit rows (so CVSettings.burn_in applies, as for every
model), and early stopping uses 10% of the training sequences, never the validation fold.
Runner adapter: gru_fit_predict(fold, **params), registered as "gru".
"""
import time

import numpy as np

from ..data import SEQ_ID
from ..features import HIST_SENSORS
from ..sequences import CHANNELS, ZSCORE_CHANNELS, SequenceEncoder
from ..splits import SEED

DEFAULTS = dict(hidden=128, layers=2, event_dim=32, input_dim=64, static_dim=4, dropout=0.2,
                lr=2e-3, weight_decay=1e-4, batch_size=64, max_epochs=40, patience=5,
                inner_val_frac=0.1, seed=0, drop=())

# Input groups that `drop` can remove (input ablations). A dropped group is set to zero everywhere,
# which is the same as deleting it: a constant input carries no information the network's biases
# do not already have. "events" zeroes the event embedding (code 0 is padding), "static" maps both
# static codes to the unseen-code embedding.
INPUT_GROUPS = {
    "timing": ["log_dt", "gap_at_floor", "gap_at_ceiling"],
    "sensor_levels": list(HIST_SENSORS),
    "sensor_z": list(ZSCORE_CHANNELS),
    "sensors": list(HIST_SENSORS) + list(ZSCORE_CHANNELS),
    "quality": ["n_missing", "n_spikes"],
    "severity": ["severity"],
    "position": ["position"],
    "events": [],
    "static": [],
}


def _drop_inputs(data, drop):
    """Zero the dropped input groups of a SequenceData in place."""
    unknown = set(drop) - set(INPUT_GROUPS)
    if unknown:
        raise ValueError(f"unknown input groups {sorted(unknown)}; choose from {sorted(INPUT_GROUPS)}")
    cols = [CHANNELS.index(c) for g in drop for c in INPUT_GROUPS[g]]
    if cols:
        data.inputs[:, :, cols] = 0.0
    if "events" in drop:
        data.events[:] = 0
    if "static" in drop:
        data.static[:] = 0


def _torch():
    import torch
    return torch


def build_net(n_classes, n_channels, static_sizes, hidden, layers, event_dim, input_dim, static_dim, dropout):
    torch = _torch()
    nn = torch.nn

    class GRUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.event = nn.Embedding(n_classes + 1, event_dim, padding_idx=0)
            self.static = nn.ModuleList([nn.Embedding(s + 1, static_dim) for s in static_sizes])
            self.inputs = nn.Sequential(nn.Linear(n_channels, input_dim), nn.GELU())
            width = event_dim + input_dim + static_dim * len(static_sizes)
            self.gru = nn.GRU(width, hidden, num_layers=layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

        def forward(self, events, inputs, static):
            T = events.shape[1]
            st = [emb(static[:, j]).unsqueeze(1).expand(-1, T, -1) for j, emb in enumerate(self.static)]
            x = torch.cat([self.event(events), self.inputs(inputs), *st], dim=-1)
            out, _ = self.gru(x)
            return self.head(out)                       # (batch, T, n_classes): logits for the NEXT event

    return GRUNet()


def _targets(data, rows, y, n_seq, T):
    """Dense (n_seq, T) target matrix with -100 (ignored) everywhere except the given rows."""
    tgt = np.full((n_seq, T), -100, np.int64)
    s, p = data.locate(rows)
    tgt[s, p] = y
    return tgt


def gru_fit_predict(fold, **params):
    """Runner adapter (see evaluate.py)."""
    torch = _torch()
    cfg = {**DEFAULTS, **params}
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(SEED + 1000 * cfg["seed"] + fold.index)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seq_ids = fold.clean[SEQ_ID].to_numpy()
    val_seq = np.unique(seq_ids[fold.val_rows])
    is_train_row = ~np.isin(seq_ids, val_seq)
    encoder = SequenceEncoder(fold.classes).fit(fold.clean[is_train_row])
    data = encoder.transform(fold.clean)
    _drop_inputs(data, cfg["drop"])
    n_seq, T = data.events.shape
    K = len(fold.classes)

    # inner split of the training sequences for early stopping
    train_seq = np.unique(data.row_sequence[is_train_row])
    inner = rng.choice(train_seq, max(1, int(len(train_seq) * cfg["inner_val_frac"])), replace=False)
    fit_seq_of_row = data.row_sequence[fold.fit_rows]
    in_inner = np.isin(fit_seq_of_row, inner)
    tgt_fit = _targets(data, fold.fit_rows[~in_inner], fold.y_fit[~in_inner], n_seq, T)
    tgt_inner = _targets(data, fold.fit_rows[in_inner], fold.y_fit[in_inner], n_seq, T)
    fit_seq = np.setdiff1d(np.unique(fit_seq_of_row), inner)

    events = torch.as_tensor(data.events)
    inputs = torch.as_tensor(data.inputs)
    static = torch.as_tensor(data.static)
    static_sizes = [len(v) for v in encoder.vocab_.values()]
    net = build_net(K, len(CHANNELS), static_sizes, cfg["hidden"], cfg["layers"], cfg["event_dim"],
                    cfg["input_dim"], cfg["static_dim"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")

    def batches(seqs, shuffle):
        order = rng.permutation(seqs) if shuffle else np.asarray(seqs)
        for i in range(0, len(order), cfg["batch_size"]):
            b = order[i:i + cfg["batch_size"]]
            L = int(data.length[b].max())
            yield (b, events[b, :L].to(device), inputs[b, :L].to(device), static[b].to(device))

    def inner_loss():
        net.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for b, ev, x, st in batches(inner, False):
                t = torch.as_tensor(tgt_inner[b, :ev.shape[1]], device=device)
                total += loss_fn(net(ev, x, st).reshape(-1, K), t.reshape(-1)).item()
                count += int((t != -100).sum())
        return total / max(count, 1)

    best, best_state, bad, t0 = np.inf, None, 0, time.time()
    for epoch in range(cfg["max_epochs"]):
        net.train()
        for b, ev, x, st in batches(fit_seq, True):
            t = torch.as_tensor(tgt_fit[b, :ev.shape[1]], device=device)
            n = int((t != -100).sum())
            if n == 0:
                continue
            loss = loss_fn(net(ev, x, st).reshape(-1, K), t.reshape(-1)) / n
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        score = inner_loss()
        if score < best - 1e-4:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    net.load_state_dict(best_state)
    print(f"  gru fold {fold.index}: {epoch + 1} epochs, best inner loss {best:.4f} ({time.time() - t0:.0f}s on {device})")

    # predict the validation prefixes: logits at (sequence, position of the last observed event)
    net.eval()
    vs, vp = data.locate(fold.val_rows)
    P = np.zeros((len(fold.val_rows), K))
    with torch.no_grad():
        for b, ev, x, st in batches(np.unique(vs), False):
            probs = torch.softmax(net(ev, x, st).double(), dim=-1).cpu().numpy()
            for j, s in enumerate(b):
                here = vs == s
                P[here] = probs[j, vp[here]]
    return P / P.sum(1, keepdims=True)
