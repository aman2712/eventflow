"""Discrete hidden Markov model over event types (EM / Baum-Welch, numpy only).

Used in the EDA to ask "does the event stream look like a few hidden operating regimes?":
fit HMMs with an increasing number of hidden states and compare their held-out next-event
Log Loss. Each state emits event types with its own distribution and persists for a while,
so a fitted model can be read as a set of named regimes (e.g. 'cooling-fault episode').

Sequences are passed as a padded integer matrix (n_sequences, max_len) with -1 after the end.
"""
import numpy as np


def pad_sequences(events, starts, lengths, mask=None):
    """Padded (n, max_len) matrix of event codes (-1 = padding) for the selected sequences."""
    sel = [(s, l) for i, (s, l) in enumerate(zip(starts, lengths)) if mask is None or mask[i]]
    T = max(l for _, l in sel)
    X = np.full((len(sel), T), -1, dtype=np.int64)
    for i, (s, l) in enumerate(sel):
        X[i, :l] = events[s:s + l]
    return X


class DiscreteHMM:
    def __init__(self, n_states, n_symbols, n_iter=80, tol=1e-4, seed=0):
        self.S, self.K, self.n_iter, self.tol, self.seed = n_states, n_symbols, n_iter, tol, seed

    def _init(self):
        rng = np.random.default_rng(self.seed)
        S, K = self.S, self.K
        self.pi_ = rng.dirichlet(np.ones(S))
        A = rng.dirichlet(np.ones(S) * 5, size=S) + np.eye(S) * 2      # sticky start: regimes persist
        self.A_ = A / A.sum(1, keepdims=True)
        self.B_ = rng.dirichlet(np.ones(K), size=S)

    def _forward(self, X):
        N, T = X.shape
        M = X >= 0
        e = self.B_[:, np.maximum(X, 0)].transpose(1, 2, 0)            # (N, T, S) emission probs
        al = np.zeros((N, T, self.S))
        c = np.ones((N, T))
        a = self.pi_ * e[:, 0]
        c[:, 0] = a.sum(1)
        al[:, 0] = a / c[:, 0, None]
        for t in range(1, T):
            a = (al[:, t - 1] @ self.A_) * e[:, t]
            m = M[:, t]
            a = np.where(m[:, None], a, al[:, t - 1])
            c[:, t] = np.where(m, a.sum(1), 1.0)
            al[:, t] = a / c[:, t, None]
        return al, c, e, M

    def fit(self, X):
        self._init()
        prev = -np.inf
        for it in range(self.n_iter):
            al, c, e, M = self._forward(X)
            ll = np.log(c).sum()
            N, T, S = al.shape
            be = np.ones((N, T, S))
            for t in range(T - 2, -1, -1):
                b = (e[:, t + 1] * be[:, t + 1]) @ self.A_.T / c[:, t + 1, None]
                be[:, t] = np.where(M[:, t + 1][:, None], b, be[:, t + 1])
            g = al * be * M[..., None]
            xi = np.zeros((S, S))
            for t in range(T - 1):
                m = M[:, t + 1]
                x = al[:, t, :, None] * self.A_[None] * (e[:, t + 1] * be[:, t + 1])[:, None, :] / c[:, t + 1, None, None]
                xi += x[m].sum(0)
            self.pi_ = g[:, 0].sum(0) / g[:, 0].sum()
            self.A_ = xi / xi.sum(1, keepdims=True)
            Xc = np.maximum(X, 0)
            B = np.stack([(g * (Xc == k)[..., None]).sum((0, 1)) for k in range(self.K)], axis=1)
            self.B_ = (B + 1e-3) / (B + 1e-3).sum(1, keepdims=True)
            self.train_loglik_, self.n_iter_ = ll, it + 1
            if ll - prev < self.tol * abs(ll):
                break
            prev = ll
        return self

    def filtered_states(self, X):
        """(n, max_len, n_states): P(hidden state at t | events 0..t). Uses no event after t."""
        alpha, *_ = self._forward(X)
        return alpha

    def next_event_logloss(self, X, min_pos=29):
        """Held-out Log Loss of predicting event t+1 from events 0..t (filtering), for t >= min_pos."""
        N, T = X.shape
        M = X >= 0
        Xc = np.maximum(X, 0)
        e = self.B_[:, Xc].transpose(1, 2, 0)
        a = self.pi_ * e[:, 0]
        a /= a.sum(1, keepdims=True)
        tot, cnt = 0.0, 0
        for t in range(1, T):
            pred = (a @ self.A_) @ self.B_
            m = M[:, t]
            if t - 1 >= min_pos:
                tot += -np.log(pred[np.arange(N), Xc[:, t]][m]).sum()
                cnt += int(m.sum())
            a2 = (a @ self.A_) * e[:, t]
            a2 /= a2.sum(1, keepdims=True)
            a = np.where(m[:, None], a2, a)
        return tot / cnt, cnt

    def stationary(self):
        w, v = np.linalg.eig(self.A_.T)
        s = np.real(v[:, np.argmin(np.abs(w - 1))])
        return s / s.sum()
