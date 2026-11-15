"""How every deep sequence model is trained and scored, so the networks differ only in architecture.

fit_predict_sequences(fold, make_net, cfg) takes a network builder and does the rest, exactly as
models/gru.py does for the GRU (tests/test_transformer.py checks that the two give identical
predictions for the same network and seed):

  inputs     sequences.SequenceEncoder fitted on the fold's training sequences only
  targets    exactly the runner's fit rows, so CVSettings.burn_in applies as for every model
  stopping   10% of the training sequences are held out; training stops when their loss has not
             improved for `patience` epochs, and the best epoch's weights are kept. The validation
             fold is never used for training or stopping.
  scoring    the network's next-event distribution at the last observed event of each
             validation prefix

A network takes (events, inputs, static) for a batch of sequences and returns logits for the
NEXT event at every position; its output at position p must depend only on positions <= p.
"""
import time

import numpy as np

from ..data import SEQ_ID
from ..sequences import CHANNELS, SequenceEncoder
from ..splits import SEED

TRAINING_DEFAULTS = dict(lr=2e-3, weight_decay=1e-4, batch_size=64, max_epochs=40, patience=5,
                         inner_val_frac=0.1, seed=0)
IGNORE = -100          # target value of positions that are not training targets


def fit_predict_sequences(fold, make_net, cfg, label):
    """Train make_net(n_classes, n_channels, static_sizes) on the fold; return (n_val, n_classes) P.

    cfg holds TRAINING_DEFAULTS' keys; `label` names the model in the progress line.
    """
    import torch
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(SEED + 1000 * cfg["seed"] + fold.index)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seq_ids = fold.clean[SEQ_ID].to_numpy()
    is_train_row = ~np.isin(seq_ids, np.unique(seq_ids[fold.val_rows]))
    encoder = SequenceEncoder(fold.classes).fit(fold.clean[is_train_row])
    data = encoder.transform(fold.clean)
    n_seq, T = data.events.shape
    K = len(fold.classes)

    train_seq = np.unique(data.row_sequence[is_train_row])
    inner = rng.choice(train_seq, max(1, int(len(train_seq) * cfg["inner_val_frac"])), replace=False)
    fit_seq_of_row = data.row_sequence[fold.fit_rows]
    in_inner = np.isin(fit_seq_of_row, inner)
    tgt_fit = _targets(data, fold.fit_rows[~in_inner], fold.y_fit[~in_inner], n_seq, T)
    tgt_inner = _targets(data, fold.fit_rows[in_inner], fold.y_fit[in_inner], n_seq, T)
    fit_seq = np.setdiff1d(np.unique(fit_seq_of_row), inner)

    events, inputs, static = (torch.as_tensor(a) for a in (data.events, data.inputs, data.static))
    static_sizes = [len(v) for v in encoder.vocab_.values()]
    net = make_net(K, len(CHANNELS), static_sizes).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE, reduction="sum")

    def batches(seqs, shuffle):
        order = rng.permutation(seqs) if shuffle else np.asarray(seqs)
        for i in range(0, len(order), cfg["batch_size"]):
            b = order[i:i + cfg["batch_size"]]
            L = int(data.length[b].max())
            yield b, events[b, :L].to(device), inputs[b, :L].to(device), static[b].to(device)

    def inner_loss():
        net.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for b, ev, x, st in batches(inner, False):
                t = torch.as_tensor(tgt_inner[b, :ev.shape[1]], device=device)
                total += loss_fn(net(ev, x, st).reshape(-1, K), t.reshape(-1)).item()
                count += int((t != IGNORE).sum())
        return total / max(count, 1)

    best, best_state, bad, t0 = np.inf, None, 0, time.time()
    for epoch in range(cfg["max_epochs"]):
        net.train()
        for b, ev, x, st in batches(fit_seq, True):
            t = torch.as_tensor(tgt_fit[b, :ev.shape[1]], device=device)
            n = int((t != IGNORE).sum())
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
    print(f"  {label} fold {fold.index}: {epoch + 1} epochs, best inner loss {best:.4f} "
          f"({time.time() - t0:.0f}s on {device})", flush=True)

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


def split_params(params, architecture_defaults):
    """(architecture settings, training settings) from a config's params; unknown keys fail."""
    unknown = set(params) - set(architecture_defaults) - set(TRAINING_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}")
    architecture = {k: params.get(k, v) for k, v in architecture_defaults.items()}
    training = {k: params.get(k, v) for k, v in TRAINING_DEFAULTS.items()}
    return architecture, training


def _targets(data, rows, y, n_seq, T):
    """Dense (n_seq, T) target matrix: the given rows' targets, IGNORE everywhere else."""
    tgt = np.full((n_seq, T), IGNORE, np.int64)
    s, p = data.locate(rows)
    tgt[s, p] = y
    return tgt
