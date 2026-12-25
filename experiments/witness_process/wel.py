"""Witness escape ladder (WEL): the witness levels read as the context ladder of a relational PPM code.

For a query (s, r, t) and the history strictly before t:
  C3 = objects of the stream (s, r)            (W3)
  C2 = other partners of s, any relation        (W2)
  C1 = partners of partners (two hops)          (W1)
  C0 = every other entity seen before t         (W0)
  Cn = entities never seen                      (Wn)
P(o) = P(level of o) * p_level(o), with escape probabilities taken from the stream's own statistics:
  P(not W3)             = escape of the (s, r) stream (Good-Turing N1/n, Witten-Bell d/(n+d), ...)
  P(W2 | not W3)        = A / (A + M_s),  A = (1 - M_s) * (s's partner mass on C2),  M_s = Good-Turing missing
                           mass of s's partner stream (PPM exclusion: C3 items are removed from the parent)
  P(W1 | not W3, W2)    = k1, P(W0 | not W3, W2, W1) = k0   (two constants fitted on valid)
Within a level, p_k(o) is proportional to power-law-discounted counts sum_i (t - tau_i)^(-gamma) (Law R).
Every quantity uses facts strictly before t. Pure numpy; incremental in time."""
import numpy as np
from collections import defaultdict


class WEL:
    def __init__(self, NE, NR2, gamma=1.0, escape="wb", k1=0.75, k0=0.9, pop_window=30):
        self.NE, self.NR2 = NE, NR2
        self.gamma, self.escape, self.k1, self.k0 = gamma, escape, k1, k0
        self.pop_window = pop_window
        self.s3 = defaultdict(lambda: defaultdict(list))   # (s, r) -> o -> [times]
        self.s2 = defaultdict(lambda: defaultdict(list))   # s -> o -> [times]
        self.nb = defaultdict(set)                         # s -> partners
        self.seen = np.zeros(NE, bool)
        self.relc = np.zeros((NR2, NE))                    # answers of r, all time
        self.relrec = defaultdict(list)                    # r -> [(t, o)] recent, for a windowed popularity
        self.glob = np.zeros(NE)

    # ------------------------------------------------------------------ history
    def add(self, facts):
        """facts: int array (k, 4) of (s, r, o, t), with inverse facts already included."""
        for s, r, o, t in facts.tolist():
            self.s3[(s, r)][o].append(t)
            self.s2[s][o].append(t)
            self.nb[s].add(o)
            self.seen[s] = self.seen[o] = True
            self.relc[r, o] += 1
            self.glob[o] += 1

    # ------------------------------------------------------------------ escapes
    @staticmethod
    def _stream_stats(d):
        counts = np.fromiter((len(v) for v in d.values()), float, len(d))
        n = counts.sum()
        return n, len(counts), float((counts == 1).sum())

    def esc(self, n, d, n1):
        if n == 0:
            return 1.0
        if self.escape == "gt":                    # Good-Turing, kept away from 0 and 1
            return min(max(n1, 0.5) / n, 1.0 - 0.5 / (n + 1))
        if self.escape == "wb":                    # Witten-Bell / PPM-C
            return d / (n + d)
        if self.escape == "ppmd":                  # PPM-D
            return d / (2 * n)
        raise ValueError(self.escape)

    def missing_mass_gt(self, s, r):
        """Plain Good-Turing estimate of P(next object of (s, r) is new to the stream). 1 if no history."""
        d = self.s3.get((s, r))
        if not d:
            return 1.0
        n, _, n1 = self._stream_stats(d)
        return n1 / n

    def _w(self, times, t):
        a = t - np.asarray(times, float)
        return float(np.sum(np.maximum(a, 1.0) ** (-self.gamma)))

    # ------------------------------------------------------------------ the predictive distribution
    def logprob(self, s, r, t, twohop_vec=None):
        """log P(o) for every entity, the level of every entity (3, 2, 1, 0, -1) and the escapes used."""
        NE = self.NE
        lev = np.full(NE, -1, np.int8)
        lev[self.seen] = 0
        p = np.zeros(NE)
        # level 1: two-hop walk weights (given, or computed from partner sets)
        if twohop_vec is None:
            twohop_vec = np.zeros(NE)
            for x in self.nb.get(s, ()):
                nx = self.nb[x]
                if nx:
                    idx = np.fromiter(nx, int, len(nx))
                    twohop_vec[idx] += 1.0 / len(nx)
        w1 = twohop_vec.copy()
        lev[(w1 > 0) & self.seen] = 1
        d2 = self.s2.get(s, {})
        o2 = np.fromiter(d2.keys(), int, len(d2)) if d2 else np.zeros(0, int)
        lev[o2] = 2
        d3 = self.s3.get((s, r), {})
        o3 = np.fromiter(d3.keys(), int, len(d3)) if d3 else np.zeros(0, int)
        lev[o3] = 3
        # escapes
        n3, dd3, n13 = self._stream_stats(d3) if d3 else (0, 0, 0)
        e3 = self.esc(n3, dd3, n13)
        if d2:
            c2 = np.fromiter((len(v) for v in d2.values()), float, len(d2))
            n2 = c2.sum()
            Ms = max(float((c2 == 1).sum()), 0.5) / n2
            in_c2 = lev[o2] == 2
            frac = c2[in_c2].sum() / n2
            A = (1 - Ms) * frac
            p2_given = A / (A + Ms) if A + Ms > 0 else 0.0
        else:
            p2_given = 0.0
        present = {k: bool((lev == k).any()) for k in (3, 2, 1, 0, -1)}
        stay = {3: 1 - e3, 2: p2_given, 1: self.k1, 0: self.k0, -1: 1.0}
        order = (3, 2, 1, 0, -1)
        Pk, rest = {}, 1.0
        for i, k in enumerate(order):
            if not present[k]:
                Pk[k] = 0.0
                continue
            lower = any(present[j] for j in order[i + 1:])
            Pk[k] = rest * (stay[k] if lower else 1.0)
            rest -= Pk[k]
        P3, P2, P1, P0, Pn = (Pk[k] for k in order)
        # within-level distributions
        if len(o3):
            w = np.array([self._w(d3[o], t) for o in o3.tolist()])
            p[o3] = P3 * w / w.sum()
        m2 = o2[lev[o2] == 2]
        if len(m2):
            w = np.array([self._w(d2[o], t) for o in m2.tolist()])
            p[m2] = P2 * w / w.sum()
        m1 = lev == 1
        if m1.any():
            p[m1] = P1 * w1[m1] / w1[m1].sum()
        m0 = lev == 0
        if m0.any():
            q = self.relc[r, m0] + 0.1 * self.glob[m0] + 1e-3
            p[m0] = P0 * q / q.sum()
        mn = lev == -1
        if mn.any():
            p[mn] = Pn / mn.sum()
        lp = np.log(np.maximum(p, 1e-300))
        return lp, lev, dict(e3=e3, P=(P3, P2, P1, P0, Pn), n3=n3)


def filtered_rr(score, o, filt_out):
    """Reciprocal rank of o (ties half) after removing the other true answers filt_out."""
    v = score.copy()
    if len(filt_out):
        v[list(filt_out)] = -np.inf
    so = v[o]
    gt = (v > so).sum()
    eq = (v == so).sum()
    return 1.0 / (1 + gt + (eq - 1) / 2)
