"""Smoothed n-gram next-event model (the classical, event-only baseline).

P_k(y | last k events) = (count(context, y) + beta * P_{k-1}(y | last k-1 events)) / (count(context) + beta)

Each order backs off to the order below with a Dirichlet prior of strength `beta`, down to the
add-one smoothed class prior at order 0. Unseen contexts therefore fall back gracefully, and
the model always returns a proper distribution (rows sum to 1), which Log Loss requires.
"""
import numpy as np


def context_matrix(events, positions, order):
    """(n, order) matrix of the previous `order` events up to and including each row, most recent last.

    `events` are integer event codes for rows sorted by (sequence, index); `positions` is each
    row's 0-based index inside its sequence. Entries that would cross a sequence start are -1.
    """
    events = np.asarray(events)
    positions = np.asarray(positions)
    C = np.full((len(events), order), -1, dtype=np.int64)
    for j in range(order):
        col = order - 1 - j                # j steps back goes to column order-1-j
        if j == 0:
            C[:, col] = events
        else:
            C[j:, col] = events[:-j]
            C[positions < j, col] = -1
    return C


def ngram_fit_predict(fold, order=3, beta=8.0):
    """Model function for cv.cross_validate. order=0 is the training prior, order=1 the transition table."""
    C = context_matrix(fold.ev, fold.pos, order)
    model = NGramModel(order, beta, len(fold.classes)).fit(C[fold.fit_rows], fold.y_fit)
    return model.predict_proba(C[fold.val_rows])


class NGramModel:
    def __init__(self, order=3, beta=8.0, n_classes=14):
        self.order, self.beta, self.k = int(order), float(beta), int(n_classes)

    def _key(self, c):
        return (c * (self.k ** np.arange(c.shape[1] - 1, -1, -1))).sum(1)

    def fit(self, contexts, y):
        """contexts: (n, >=order) from context_matrix; y: next-event codes."""
        y = np.asarray(y, int)
        self.prior_ = (np.bincount(y, minlength=self.k) + 1.0) / (len(y) + self.k)
        self.tables_ = []
        for o in range(1, self.order + 1):
            c = contexts[:, -o:]
            ok = (c >= 0).all(1)
            key = self._key(c[ok])
            uj, cj = np.unique(key * self.k + y[ok], return_counts=True)
            uk, ck = np.unique(key, return_counts=True)
            self.tables_.append((uj, cj, uk, ck))
        return self

    @property
    def prior(self):
        return self.prior_

    def predict_proba(self, contexts, return_coverage=False):
        """Next-event distribution per context row. With return_coverage, also the share of rows whose
        order-o context was seen in training, for each order o (how often back-off is needed)."""
        P = np.tile(self.prior_, (len(contexts), 1))
        coverage = []
        for o, (uj, cj, uk, ck) in enumerate(self.tables_, start=1):
            c = contexts[:, -o:]
            ok = (c >= 0).all(1)
            key = np.where(ok, self._key(np.maximum(c, 0)), -1)
            q = key[:, None] * self.k + np.arange(self.k)[None, :]
            i = np.clip(np.searchsorted(uj, q), 0, len(uj) - 1)
            cnt = np.where(uj[i] == q, cj[i], 0)
            ik = np.clip(np.searchsorted(uk, key), 0, len(uk) - 1)
            kc = np.where((uk[ik] == key) & ok, ck[ik], 0)
            P = np.where(ok[:, None], (cnt + self.beta * P) / (kc[:, None] + self.beta), P)
            coverage.append(float(np.mean(kc > 0)))
        return (P, coverage) if return_coverage else P

    def sample(self, contexts, steps, rng, temperature=1.0):
        """Ancestral sampling of `steps` future events from each context row (for the generative study)."""
        C = np.asarray(contexts)[:, -self.order:].copy() if self.order else np.zeros((len(contexts), 0), int)
        out = np.zeros((len(C), steps), int)
        for s in range(steps):
            P = self.predict_proba(C) if self.order else np.tile(self.prior_, (len(C), 1))
            if temperature != 1.0:
                P = P ** (1.0 / temperature)
                P /= P.sum(1, keepdims=True)
            nxt = np.minimum((P.cumsum(1) < rng.random((len(C), 1))).sum(1), self.k - 1)
            out[:, s] = nxt
            if self.order:
                C = np.hstack([C[:, 1:], nxt[:, None]])
        return out
