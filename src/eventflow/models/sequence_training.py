"""How every deep sequence model is trained and scored, so the networks differ only in architecture.

`sequence_model(build, defaults, label)` turns a network builder into a model function for
cv.cross_validate. Every network is then trained and scored the same way:

  inputs     features.sequences.SequenceEncoder fitted on the fold's training sequences only, minus
             any input groups named in `drop` (input ablations)
  targets    exactly the fold's fit rows, so the burn-in setting applies as for every model
  stopping   10% of the training sequences are held out; training stops when their loss has not
             improved for `patience` epochs, and the best epoch's weights are kept. The validation
             fold is never used for training or stopping.
  scoring    the network's next-event distribution at the last observed event of each
             validation prefix

A network takes (events, inputs, static) for a batch of sequences and returns logits for the NEXT
event at every position; its output at position p must depend only on positions <= p.
"""
import time
from functools import partial

import numpy as np

from ..features.sequences import CHANNELS, SequenceEncoder
from ..splits import SEED

TRAINING_DEFAULTS = dict(lr=2e-3, weight_decay=1e-4, batch_size=64, max_epochs=40, patience=5,
                         inner_val_frac=0.1, seed=0)
IGNORE = -100              # target value of positions that are not training targets
MIN_IMPROVEMENT = 1e-4     # an epoch must beat the best inner loss by this much to count as better
MAX_GRAD_NORM = 1.0


def sequence_model(build, architecture_defaults, label):
    """A model function for cv.cross_validate from a network builder and its default architecture.

    The model function takes architecture settings, TRAINING_DEFAULTS settings and `drop` (input
    groups to remove) as keyword arguments; unknown names fail. Its `train` attribute takes the
    same arguments and returns the trained network and its TrainedNetwork wrapper instead of
    predictions (the generation study uses it).
    """
    def train(fold, drop=(), **params):
        unknown = set(params) - set(architecture_defaults) - set(TRAINING_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown parameters {sorted(unknown)}")
        architecture = {k: params.get(k, v) for k, v in architecture_defaults.items()}
        training = {k: params.get(k, v) for k, v in TRAINING_DEFAULTS.items()}
        return train_network(fold, partial(build, **architecture), training, label, drop)

    def fit_predict(fold, drop=(), **params):
        net, trained = train(fold, drop, **params)
        return trained.predict(net)

    fit_predict.__name__ = f"{label}_fit_predict"
    fit_predict.parameters = set(architecture_defaults) | set(TRAINING_DEFAULTS) | {"drop"}
    fit_predict.train = train
    return fit_predict


def train_network(fold, make_net, cfg, label, drop=()):
    """Train make_net(n_classes, n_channels, static_sizes) on the fold.

    Returns (network, TrainedNetwork); TrainedNetwork.predict(network) gives the (n_val, n_classes)
    probabilities. cfg holds TRAINING_DEFAULTS' keys; `label` names the model in the progress line.
    """
    import torch
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(SEED + 1000 * cfg["seed"] + fold.index)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    static_sizes, data = encoded_sequences(fold)
    if drop:
        data = data.without(drop)
    trained = TrainedNetwork(fold, data, rng, cfg, device)
    net = make_net(len(fold.classes), len(CHANNELS), static_sizes).to(device)
    t0 = time.time()
    epochs, best = trained.train(net)
    print(f"  {label} fold {fold.index}: {epochs} epochs, best inner loss {best:.4f} "
          f"({time.time() - t0:.0f}s on {device})", flush=True)
    return net, trained


def encoded_sequences(fold):
    """(static vocabulary sizes, SequenceData) of the fold, encoded once and kept in fold.cache."""
    if "sequences" not in fold.cache:
        encoder = SequenceEncoder(fold.classes).fit(fold.clean[fold.in_train])
        fold.cache["sequences"] = (encoder.static_sizes, encoder.transform(fold.clean))
    return fold.cache["sequences"]


class TrainedNetwork:
    """One network trained on one fold: its inputs, batching, early stopping on inner sequences, scoring."""

    def __init__(self, fold, data, rng, cfg, device):
        import torch
        self.torch, self.fold, self.data, self.rng, self.cfg, self.device = torch, fold, data, rng, cfg, device
        self.k = len(fold.classes)
        train_sequences = np.unique(data.row_sequence[fold.in_train])
        n_inner = max(1, int(len(train_sequences) * cfg["inner_val_frac"]))
        self.inner = rng.choice(train_sequences, n_inner, replace=False)
        sequence_of_fit_row = data.row_sequence[fold.fit_rows]
        in_inner = np.isin(sequence_of_fit_row, self.inner)
        self.fit_targets = self._targets(fold.fit_rows[~in_inner], fold.y_fit[~in_inner])
        self.inner_targets = self._targets(fold.fit_rows[in_inner], fold.y_fit[in_inner])
        self.fit_sequences = np.setdiff1d(np.unique(sequence_of_fit_row), self.inner)
        self.tensors = [torch.as_tensor(a) for a in (data.events, data.inputs, data.static)]
        self.loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE, reduction="sum")

    def train(self, net):
        """Train with early stopping; load the best epoch's weights. Returns (epochs run, best inner loss)."""
        opt = self.torch.optim.AdamW(net.parameters(), lr=self.cfg["lr"], weight_decay=self.cfg["weight_decay"])
        best, best_state, epochs_without_gain = np.inf, None, 0
        for epoch in range(self.cfg["max_epochs"]):
            self._train_one_epoch(net, opt)
            score = self._inner_loss(net)
            if score < best - MIN_IMPROVEMENT:
                best, epochs_without_gain = score, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= self.cfg["patience"]:
                    break
        net.load_state_dict(best_state)
        return epoch + 1, best

    def predict(self, net):
        """The next-event distribution at every validation row."""
        net.eval()
        sequences, positions = self.data.locate(self.fold.val_rows)
        P = np.zeros((len(self.fold.val_rows), self.k))
        with self.torch.no_grad():
            for b, ev, x, st in self._batches(np.unique(sequences), shuffle=False):
                probs = self.torch.softmax(net(ev, x, st).double(), dim=-1).cpu().numpy()
                for j, s in enumerate(b):
                    here = sequences == s
                    P[here] = probs[j, positions[here]]
        return P / P.sum(1, keepdims=True)

    def _train_one_epoch(self, net, opt):
        net.train()
        for b, ev, x, st in self._batches(self.fit_sequences, shuffle=True):
            targets = self.torch.as_tensor(self.fit_targets[b, :ev.shape[1]], device=self.device)
            n = int((targets != IGNORE).sum())
            if n == 0:
                continue
            loss = self.loss_fn(net(ev, x, st).reshape(-1, self.k), targets.reshape(-1)) / n
            opt.zero_grad()
            loss.backward()
            self.torch.nn.utils.clip_grad_norm_(net.parameters(), MAX_GRAD_NORM)
            opt.step()

    def _inner_loss(self, net):
        net.eval()
        total, count = 0.0, 0
        with self.torch.no_grad():
            for b, ev, x, st in self._batches(self.inner, shuffle=False):
                targets = self.torch.as_tensor(self.inner_targets[b, :ev.shape[1]], device=self.device)
                total += self.loss_fn(net(ev, x, st).reshape(-1, self.k), targets.reshape(-1)).item()
                count += int((targets != IGNORE).sum())
        return total / max(count, 1)

    def _batches(self, sequences, shuffle):
        order = self.rng.permutation(sequences) if shuffle else np.asarray(sequences)
        events, inputs, static = self.tensors
        for i in range(0, len(order), self.cfg["batch_size"]):
            b = order[i:i + self.cfg["batch_size"]]
            length = int(self.data.length[b].max())
            yield (b, events[b, :length].to(self.device), inputs[b, :length].to(self.device),
                   static[b].to(self.device))

    def _targets(self, rows, y):
        """Dense (n_seq, T) target matrix: the given rows' targets, IGNORE everywhere else."""
        targets = np.full(self.data.events.shape, IGNORE, np.int64)
        s, p = self.data.locate(rows)
        targets[s, p] = y
        return targets
