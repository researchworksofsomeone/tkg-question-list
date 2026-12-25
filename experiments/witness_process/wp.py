"""The witness process: a hierarchical, recency-discounted Pitman-Yor ladder over witness contexts.

Contexts, from most to least specific (each backs off to the next):
  L3 stream (s, r)        recency-decayed counts  c3(o) = sum over past (s,r,o,tau) of (t - tau)^(-gamma)
  L2 subject s            recency-decayed counts  c2(o) = sum over past (s,*,o,tau) of (t - tau)^(-gamma)
  L1 two-hop from s       walk counts             c1(o) = sum_m A[s,m] A[m,o]   (o != s)
  L0 relation r           continuation counts     c0(o) = #distinct subjects seen with (r, o)
  base                    uniform 1/N

Predictive rule at every level (interpolated Pitman-Yor / Kneser-Ney with fractional counts):
  P_k(o) = [max(c_k(o) - d_k, 0) + (theta_k + D_k) P_{k-1}(o)] / (theta_k + C_k),
  C_k = sum_o c_k(o),  D_k = sum_o min(c_k(o), d_k).
It sums to one exactly for any non-negative counts, so the likelihood of the true answer needs only
the counts at that answer plus (C_k, D_k). Parameters (gamma, theta_0..3, d_0..3) are fitted by
prequential log-likelihood on training history only.
"""
import numpy as np
from collections import defaultdict
from scipy.optimize import minimize

LEVELS = ("W3", "W2", "W1", "W0", "Wn")


class History:
    def __init__(self, N):
        self.N = N
        self.s3 = defaultdict(lambda: defaultdict(list))   # (s,r) -> o -> times
        self.s2 = defaultdict(lambda: defaultdict(list))   # s -> o -> times
        self.adj = defaultdict(lambda: defaultdict(int))   # s -> o -> count (undirected)
        self.cont = defaultdict(lambda: defaultdict(set))  # r -> o -> set(subjects)
        self.seen = np.zeros(N, bool)

    def add(self, facts):
        for s, r, o, t in facts:
            self.s3[(s, r)][o].append(t)
            self.s2[s][o].append(t)
            self.adj[s][o] += 1
            self.adj[o][s] += 1
            self.cont[r][o].add(s)
            self.seen[s] = self.seen[o] = True

    # ---------------- per-query raw statistics ----------------
    def two_hop(self, s):
        v = defaultdict(float)
        for m, a in self.adj.get(s, {}).items():
            for o, b in self.adj[m].items():
                if o != s:
                    v[o] += a * b
        return v

    def level_of(self, s, r, o, hop=None):
        if o in self.s3.get((s, r), {}):
            return 0
        if o in self.s2.get(s, {}):
            return 1
        if hop is None:
            hop = self.two_hop(s)
        if o in hop:
            return 2
        if self.seen[o]:
            return 3
        return 4

    def query_stats(self, s, r, t, o):
        """Compact statistics that give log P(o | history) for any parameters (used for fitting)."""
        out = {}
        for k, d in ((3, self.s3.get((s, r), {})), (2, self.s2.get(s, {}))):
            ages = [np.maximum(t - np.asarray(v, float), 1.0) for v in d.values()]
            out[k] = (ages, list(d.keys()).index(o) if o in d else -1)
        hop = self.two_hop(s)
        c1 = np.fromiter(hop.values(), float) if hop else np.zeros(0)
        out[1] = (hop.get(o, 0.0), c1)
        cr = self.cont.get(r, {})
        c0 = np.fromiter((len(x) for x in cr.values()), float) if cr else np.zeros(0)
        out[0] = (float(len(cr[o])) if o in cr else 0.0, c0)
        out["level"] = self.level_of(s, r, o, hop)
        return out

    # ---------------- full predictive distribution ----------------
    def distribution(self, s, r, t, P):
        """P = dict(gamma, theta[4], d[4]); returns probability vector over all N entities and level codes."""
        N = self.N
        p = np.full(N, 1.0 / N)
        # L0 relation continuation
        cr = self.cont.get(r, {})
        if cr:
            idx = np.fromiter(cr.keys(), int); c = np.fromiter((len(x) for x in cr.values()), float)
            p = _interp(p, idx, c, P["theta"][0], P["d"][0])
        hop = self.two_hop(s)
        if hop:
            idx = np.fromiter(hop.keys(), int); c = np.fromiter(hop.values(), float)
            p = _interp(p, idx, c, P["theta"][1], P["d"][1])
        for k, d in ((2, self.s2.get(s, {})), (3, self.s3.get((s, r), {}))):
            if d:
                idx = np.fromiter(d.keys(), int)
                c = np.array([np.sum(np.maximum(t - np.asarray(v, float), 1.0) ** (-P["gamma"])) for v in d.values()])
                p = _interp(p, idx, c, P["theta"][k], P["d"][k])
        lev = np.full(N, 4, np.int8)
        lev[self.seen] = 3
        if hop:
            lev[np.fromiter(hop.keys(), int)] = 2
        if self.s2.get(s):
            lev[np.fromiter(self.s2[s].keys(), int)] = 1
        if self.s3.get((s, r)):
            lev[np.fromiter(self.s3[(s, r)].keys(), int)] = 0
        return p, lev


def _interp(base, idx, c, theta, d):
    C = c.sum(); D = np.minimum(c, d).sum()
    out = base * ((theta + D) / (theta + C))
    out[idx] += np.maximum(c - d, 0.0) / (theta + C)
    return out


# ---------------- vectorised prequential likelihood for fitting ----------------
class FitSet:
    """Packs query_stats of many (query, answer) pairs so the log-likelihood is a few numpy reductions."""

    def __init__(self, stats, N):
        self.N = N; self.n = len(stats)
        self.level = np.array([st["level"] for st in stats])
        self.lvl = {}
        for k in (3, 2):
            qid, tid, ages, tgt = [], [], [], np.full(self.n, -1)
            ntype = 0
            for q, st in enumerate(stats):
                a_list, j = st[k]
                for jj, a in enumerate(a_list):
                    qid.append(np.full(len(a), q)); tid.append(np.full(len(a), ntype + jj)); ages.append(a)
                if j >= 0:
                    tgt[q] = ntype + j
                ntype += len(a_list)
            cat = (lambda L: np.concatenate(L) if L else np.zeros(0))
            type_q = np.zeros(ntype, int)
            tid_a = cat(tid).astype(int); qid_a = cat(qid).astype(int)
            type_q[tid_a] = qid_a
            self.lvl[k] = dict(tid=tid_a, logage=np.log(cat(ages)), type_q=type_q, ntype=ntype, tgt=tgt)
        for k in (1, 0):
            ct = np.array([st[k][0] for st in stats])
            allc = [st[k][1] for st in stats]
            q = np.concatenate([np.full(len(c), i) for i, c in enumerate(allc)]) if allc else np.zeros(0, int)
            self.lvl[k] = dict(ct=ct, c=np.concatenate(allc) if allc else np.zeros(0), q=q.astype(int))

    def loglik(self, gamma, theta, d):
        n = self.n
        p = np.full(n, 1.0 / self.N)
        for k in (0, 1):
            L = self.lvl[k]
            C = np.bincount(L["q"], L["c"], n); D = np.bincount(L["q"], np.minimum(L["c"], d[k]), n)
            p = np.where(C > 0, (np.maximum(L["ct"] - d[k], 0) + (theta[k] + D) * p) / (theta[k] + C), p)
        for k in (2, 3):
            L = self.lvl[k]
            if L["ntype"] == 0:
                continue
            ct = np.bincount(L["tid"], np.exp(-gamma * L["logage"]), L["ntype"])
            C = np.bincount(L["type_q"], ct, n); D = np.bincount(L["type_q"], np.minimum(ct, d[k]), n)
            c_tgt = np.where(L["tgt"] >= 0, ct[np.maximum(L["tgt"], 0)], 0.0)
            p = np.where(C > 0, (np.maximum(c_tgt - d[k], 0) + (theta[k] + D) * p) / (theta[k] + C), p)
        return np.log(np.maximum(p, 1e-300))


def fit(fs, gammas=(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)):
    """Grid over gamma, L-BFGS over log theta and logit d (d in (0, 1) for decayed levels, (0, 5) for count levels)."""
    best = None
    dmax = np.array([5.0, 5.0, 1.0, 1.0])

    def unpack(x):
        return np.exp(x[:4]), dmax / (1 + np.exp(-x[4:]))

    for g in gammas:
        f = lambda x: -fs.loglik(g, *unpack(x)).mean()
        r = minimize(f, np.zeros(8), method="L-BFGS-B")
        th, dd = unpack(r.x)
        if best is None or r.fun < best[0]:
            best = (r.fun, dict(gamma=g, theta=th, d=dd))
    return best[1], best[0]


def filtered_rr(score, o, filt):
    s = score.copy()
    if filt:
        s[list(filt)] = -np.inf
    gt = (s > s[o]).sum(); eq = (s == s[o]).sum() - 1
    return 1.0 / (1 + gt + 0.5 * eq)
