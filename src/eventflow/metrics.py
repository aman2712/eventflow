"""Multiclass log loss and related evaluation helpers."""
import numpy as np

EPS = 1e-15


def to_full_proba(P, model_classes, n_classes):
    """Expand a (n, k) probability matrix over `model_classes` (integer codes) to all n_classes columns."""
    P = np.asarray(P, float)
    out = np.full((P.shape[0], n_classes), 0.0)
    out[:, np.asarray(model_classes, int)] = P
    return out


def normalise(P, eps=EPS):
    """Clip to [eps, 1] and renormalise rows, exactly as sklearn.metrics.log_loss does."""
    P = np.clip(np.asarray(P, float), eps, 1.0)
    return P / P.sum(1, keepdims=True)


def nll(P, y):
    """Per-example negative log-likelihood of the true class (y = integer codes)."""
    P = normalise(P)
    return -np.log(P[np.arange(len(y)), np.asarray(y, int)])


def log_loss(P, y):
    """Multiclass Log Loss, the project metric."""
    return float(nll(P, y).mean())


def log_loss_se(P, y):
    """Standard error of the Log Loss (sd of per-example NLL / sqrt(n))."""
    v = nll(P, y)
    return float(v.std(ddof=1) / np.sqrt(len(v)))


def paired_difference(P_a, P_b, y):
    """Mean and standard error of LL(a) - LL(b) on the same rows (negative = a is better).

    Paired differences are much less noisy than comparing two independent scores, which is
    how models should be compared on one validation set (AUDIT.md, 'Evaluation noise').
    """
    d = nll(P_a, y) - nll(P_b, y)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def per_class_nll(P, y, classes):
    """Mean NLL and share of total loss for each true next-event class."""
    import pandas as pd
    v = nll(P, y)
    df = pd.DataFrame({"true": np.asarray(classes)[np.asarray(y, int)], "nll": v})
    out = df.groupby("true")["nll"].agg(n="size", mean_nll="mean")
    out["share_of_loss"] = out["n"] * out["mean_nll"] / v.sum()
    return out.sort_values("share_of_loss", ascending=False)
