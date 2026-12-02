"""The generation study: the GRU as an autoregressive generator of event sequences.

A study with `kind: generation` (configs/studies/generation.yaml). The predictive GRU reads sensor
readings, which do not exist after the first generated step, so the study trains an events-only
version of it: the same network with every other input group removed (`params.drop`). That model
is trained on the training sequences of one fold; its next-event Log Loss on the fold's validation
rows is logged, which also measures what the non-event inputs are worth.

Generation. Each validation sequence of the fold is cut the way the test set was built, 30 events
before its end. From each prefix, `samples` continuations of `steps` events are drawn by ancestral
sampling: sample the next event from the model's distribution (divided by `temperature` in log
space), feed it back, repeat. Greedy decoding (always the most likely event) is run as a contrast,
together with two simpler generators: a smoothed 3-gram, and a unigram sampler that ignores order.

Diagnostics compare each generator's continuations with the real last 30 events of the same
sequences. Divergences are Jensen-Shannon (base 2, 0 = identical, 1 = disjoint); each is computed
once per sample index (one continuation per prefix, the size of the real set) and averaged.

  marginal     js_events: event frequencies
  ordering     js_bigrams, js_trigrams: frequencies of consecutive pairs and triples
  longer range js_run_length: lengths of runs of the same event
               js_recurrence: events since the same event last occurred, looking back into the prefix
  diversity    distinct_3: unique trigrams / all trigrams in the set
               duplicate_rate: share of prefixes where two of their continuations are identical
               pairwise_agreement: mean share of positions on which two continuations of a prefix agree
  memorisation in_training_10gram: share of 10-event windows found verbatim in the training sequences,
               to be read against the same share for the real continuations

`real_other_fold` holds the real endings of another fold's validation sequences: the divergences a
set of real sequences has from these ones by chance, the floor a perfect generator would reach.
Those sequences are training data for this fold, so their memorisation share is left blank.
Tables go to results/generation/.
"""
import json

import numpy as np
import pandas as pd

from .config import variant_config
from .data import CUT_FROM_END
from .experiment import folds_for
from .features.history import short_name
from .metrics import log_loss, log_loss_se
from .models import MODELS
from .models.ngram import NGramModel, context_matrix
from .paths import GENERATION_DIR, RUN_LOG, SAMPLE_RUN_LOG
from .splits import SEED
from .tracking import log_experiment

RUN_LENGTH_CAP = 10
RECURRENCE_CAP = 60          # "events since the same event" beyond this, or never, share one bin
MEMORY_WINDOW = 10
EXAMPLE_TAIL = 8             # prefix events shown before each example continuation


def run_study(study, spec, task=None, sample=None):
    out = GENERATION_DIR if not sample else GENERATION_DIR / f"sample{sample}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = variant_config(spec, {})
    folds = folds_for(cfg, sample)
    fold = folds[spec.get("fold", 0)]
    net, trained = MODELS[cfg["model"]].train(fold, **cfg.get("params", {}))
    _log_score(study, cfg, fold, trained.predict(net), sample)
    if np.any(trained.data.inputs):
        raise ValueError("generation needs an events-only model: drop every input group but `events`")

    steps, samples = spec.get("steps", CUT_FROM_END), spec.get("samples", 10)
    sequences, prefix_lengths = held_out_prefixes(fold, trained.data, steps)
    events = trained.data.events - 1                                   # codes 0..K-1, -1 on padding
    real = np.stack([events[s, p:p + steps] for s, p in zip(sequences, prefix_lengths)])
    torch_seed, rng = spec.get("seed", 0), np.random.default_rng(SEED)
    generated = {
        "gru": sample_gru(net, trained, sequences, prefix_lengths, samples, steps, spec.get("temperature", 1.0), torch_seed),
        "gru_greedy": sample_gru(net, trained, sequences, prefix_lengths, 1, steps, 0.0, torch_seed),
        "ngram3": sample_ngram(fold, 3, events, sequences, prefix_lengths, samples, steps, rng),
        "unigram": sample_ngram(fold, 0, events, sequences, prefix_lengths, samples, steps, rng),
    }
    other = folds[(fold.index + 1) % len(folds)]
    other_sequences, other_lengths = held_out_prefixes(other, trained.data, steps)
    generated["real_other_fold"] = np.stack([events[s, p:p + steps] for s, p in zip(other_sequences, other_lengths)])[:, None]

    training = training_windows(fold, events, trained.data, MEMORY_WINDOW)
    reference = statistics(real, events, sequences, prefix_lengths)
    rows = [{"generator": name, "samples_per_prefix": c.shape[1],
             **diagnostics(c, reference, events, sequences, prefix_lengths, None if name == "real_other_fold" else training)}
            for name, c in generated.items()]
    rows.append({"generator": "real (reference)", "samples_per_prefix": 1, **diversity(real[:, None], training)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "diagnostics.csv", index=False)
    examples(fold.classes, events, sequences, prefix_lengths, real, generated["gru"], spec.get("examples", 4)).to_csv(
        out / "examples.csv", index=False)
    np.savez_compressed(out / "continuations.npz", real=real, sequences=sequences, prefix_lengths=prefix_lengths,
                        **{k: v for k, v in generated.items() if k != "real_other_fold"})
    (out / "settings.json").write_text(json.dumps({"prefixes": len(sequences), "samples": samples, "steps": steps,
                                                    "temperature": spec.get("temperature", 1.0), "fold": fold.index}) + "\n")
    print(table.round(4).to_string())
    print(f"-> {out}")
    return table


def task_count(spec):
    return 1


def held_out_prefixes(fold, data, steps):
    """(sequence numbers, prefix lengths): each validation sequence of the fold, cut `steps` events before its end."""
    sequences = np.unique(data.row_sequence[~fold.in_train])
    return sequences, data.length[sequences] - steps


def sample_gru(net, trained, sequences, prefix_lengths, samples, steps, temperature, seed):
    """(n_prefixes, samples, steps) sampled event codes; temperature 0 means greedy decoding.

    Prefixes are grouped by length so the GRU state after each prefix's last event is exact.
    """
    import torch
    device, data = trained.device, trained.data
    generator = torch.Generator(device=device).manual_seed(seed)
    out = np.zeros((len(sequences), samples, steps), np.int64)
    net.eval()
    with torch.no_grad():
        for length in np.unique(prefix_lengths):
            group = np.flatnonzero(prefix_lengths == length)
            s = np.repeat(sequences[group], samples)
            static = torch.as_tensor(data.static[s], device=device)
            logits, state = net.forward_with_state(torch.as_tensor(data.events[s, :length], device=device),
                                                   torch.as_tensor(data.inputs[s, :length], device=device), static)
            blank = torch.zeros((len(s), 1, data.inputs.shape[2]), device=device)
            for step in range(steps):
                nxt = _choose(logits[:, -1], temperature, generator)
                out[group, :, step] = nxt.view(len(group), samples).cpu().numpy()
                logits, state = net.forward_with_state((nxt + 1).view(-1, 1), blank, static, state)
    return out


def _choose(logits, temperature, generator):
    import torch
    if temperature == 0:
        return logits.argmax(-1)
    return torch.multinomial(torch.softmax(logits.double() / temperature, -1), 1, generator=generator).squeeze(-1)


def sample_ngram(fold, order, events, sequences, prefix_lengths, samples, steps, rng):
    """(n_prefixes, samples, steps) from an n-gram fitted on the fold's training rows."""
    model = NGramModel(order, 8.0, len(fold.classes)).fit(context_matrix(fold.ev, fold.pos, order)[fold.fit_rows], fold.y_fit)
    width = max(order, 1)
    contexts = np.stack([events[s, p - width:p] for s, p in zip(sequences, prefix_lengths)])
    drawn = model.sample(np.repeat(contexts, samples, axis=0), steps, rng)
    return drawn.reshape(len(sequences), samples, steps)


def statistics(continuations, events, sequences, prefix_lengths):
    """The count tables the divergences compare, for one continuation per prefix."""
    return {"events": _counts(continuations, 1), "bigrams": _counts(continuations, 2),
            "trigrams": _counts(continuations, 3), "run_length": _run_lengths(continuations),
            "recurrence": _recurrence(continuations, events, sequences, prefix_lengths)}


def diagnostics(continuations, reference, events, sequences, prefix_lengths, training):
    """Divergences from the real continuations' statistics (`reference`), plus diversity. `training`
    (None for sequences the generator was trained on) is the set of training 10-event windows."""
    per_sample = []
    for k in range(continuations.shape[1]):
        mine = statistics(continuations[:, k], events, sequences, prefix_lengths)
        per_sample.append({f"js_{name}": _js(mine[name], reference[name]) for name in reference})
    return {**pd.DataFrame(per_sample).mean().to_dict(), **diversity(continuations, training)}


def diversity(continuations, training=None):
    """Distinct trigrams per set of one continuation per prefix (the size of the real set), duplicates
    and agreement between a prefix's continuations, and the share of 10-event windows seen in training."""
    n, samples, steps = continuations.shape
    out = {"distinct_3": float(np.mean([_distinct(continuations[:, k], 3) for k in range(samples)]))}
    if training is not None:
        out["in_training_10gram"] = float(np.isin(_windows(continuations.reshape(n * samples, steps), MEMORY_WINDOW),
                                                  training).mean())
    if samples > 1:
        same = continuations[:, :, None, :] == continuations[:, None, :, :]
        pairs = ~np.eye(samples, dtype=bool)
        out["duplicate_rate"] = float(same.all(-1)[:, pairs].any(-1).mean())
        out["pairwise_agreement"] = float(same.mean(-1)[:, pairs].mean())
    return out


def _distinct(sequences, width):
    windows = _windows(sequences, width)
    return len(np.unique(windows)) / len(windows)


def training_windows(fold, events, data, width):
    """Every `width`-event window of the fold's training sequences, as integers."""
    sequences = np.unique(data.row_sequence[fold.in_train])
    return np.unique(np.concatenate([_windows(events[s:s + 1, :data.length[s]], width) for s in sequences]))


def examples(classes, events, sequences, prefix_lengths, real, generated, n):
    """A few prefixes with their real continuation and three sampled ones, as event short names."""
    names = [short_name(c) for c in classes]
    show = lambda codes: " ".join(names[c] for c in codes)
    rows = []
    for i in np.random.default_rng(SEED).choice(len(sequences), n, replace=False):
        s, p = sequences[i], prefix_lengths[i]
        rows.append({"prefix": int(i), "kind": f"last {EXAMPLE_TAIL} prefix events", "events": show(events[s, p - EXAMPLE_TAIL:p])})
        rows.append({"prefix": int(i), "kind": "real continuation", "events": show(real[i])})
        rows += [{"prefix": int(i), "kind": f"GRU sample {k + 1}", "events": show(generated[i, k])} for k in range(3)]
    return pd.DataFrame(rows)


def _windows(sequences, width):
    """Every window of `width` consecutive events in each row, encoded as one integer (base 16)."""
    sequences = np.asarray(sequences, np.int64)
    if sequences.shape[1] < width:
        return np.zeros(0, np.int64)
    view = np.lib.stride_tricks.sliding_window_view(sequences, width, axis=1).reshape(-1, width)
    return (view * (16 ** np.arange(width - 1, -1, -1))).sum(1)


def _counts(sequences, width):
    values, counts = np.unique(_windows(sequences, width), return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


def _run_lengths(sequences):
    lengths = []
    for row in sequences:
        change = np.flatnonzero(np.r_[True, row[1:] != row[:-1], True])
        lengths += np.minimum(np.diff(change), RUN_LENGTH_CAP).tolist()
    values, counts = np.unique(lengths, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


def _recurrence(continuations, events, sequences, prefix_lengths):
    """Distribution of 'events since the same event last occurred' over the continuation positions."""
    gaps = []
    for row, s, p in zip(continuations, sequences, prefix_lengths):
        history = list(events[s, max(0, p - RECURRENCE_CAP):p])
        for event in row:
            back = history[::-1].index(event) + 1 if event in history else RECURRENCE_CAP + 1
            gaps.append(min(back, RECURRENCE_CAP + 1))
            history.append(event)
    values, counts = np.unique(gaps, return_counts=True)
    return dict(zip(values.tolist(), counts.tolist()))


def _js(a, b):
    """Jensen-Shannon divergence (base 2) between two count dictionaries."""
    keys = sorted(set(a) | set(b))
    p = np.array([a.get(k, 0) for k in keys], float)
    q = np.array([b.get(k, 0) for k in keys], float)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    kl = lambda x: float(np.sum(x[x > 0] * np.log2(x[x > 0] / m[x > 0])))
    return (kl(p) + kl(q)) / 2


def _log_score(study, cfg, fold, P, sample):
    y = fold.y_val
    log_experiment(f"{study}/events_only_gru", cfg["model"], cfg.get("description", ""), "test_like_plus (fold 0 only)",
                   log_loss(P, y), len(y), log_loss_se(P, y), "", params=json.dumps(cfg.get("params", {})),
                   code=f"python -m eventflow study configs/studies/{study}.yaml",
                   notes="the generator's model scored as a next-event predictor on one fold",
                   log_path=RUN_LOG if sample is None else SAMPLE_RUN_LOG)
    print(f"events-only GRU, fold {fold.index}: log loss {log_loss(P, y):.4f} ± {log_loss_se(P, y):.4f}")
