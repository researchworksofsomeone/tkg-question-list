"""Regularity A / Regularity R measurements for any dataset and any set of per-question test RR arrays.

For each test question (s, r, ?, t) (with inverses, test sorted by time, stable: the order of our dumps) computes from
ALL facts strictly before t: witness level (3 same triple, 2 pair other relation, 1 two hops, 0 farther, -1 entity
never seen), W3 repeat age (time steps since the last occurrence), prior repeat count (distinct earlier times), subject
activity (events of s before t). Then per model:
  * level shares and per-level MRR (Table 1 / Table 2),
  * marginal slope of RR on log2(age) for W3 questions,
  * joint slope: least squares on log2 age + log2 count + log2(1+activity) + relation FE + time-step FE
    (two-way fixed effects removed by alternating projections),
  * matched slope: OLS slope with relation x count-bin x activity-quartile stratum fixed effects (pooled within-stratum
    slope; count bin = floor(log2 count) capped at 8, activity quartiles of log2(1+activity)),
  * 95% intervals from a time-step-block bootstrap (300 resamples of test time steps),
  * 5-fold (time-step-blocked) CV MSE of linear / piecewise-linear (hinge at median) / saturating (exp) forms in log2 a.
Usage: imported (see run_* scripts)."""
import numpy as np
from collections import defaultdict

FOLDER = {"ICEWS14": "ICEWS14s", "ICEWS18": "ICEWS18", "ICEWS05-15": "ICEWS05-15", "GDELT": "GDELT", "YAGO": "YAGO", "WIKI": "WIKI"}


def load(raw, name):
    sp = {k: np.loadtxt(f"{raw}/{FOLDER[name]}/{k}.txt", dtype=np.int64, usecols=(0, 1, 2, 3)) for k in ("train", "valid", "test")}
    allt = np.unique(np.concatenate([v[:, 3] for v in sp.values()]))
    for k in sp:
        sp[k][:, 3] = np.searchsorted(allt, sp[k][:, 3])
    NR = int(max(v[:, 1].max() for v in sp.values())) + 1
    NE = int(max(v[:, [0, 2]].max() for v in sp.values())) + 1
    return sp, NR, NE, allt


def inv(a, NR):
    b = a[:, [2, 1, 0, 3]].copy(); b[:, 1] += NR
    return np.vstack([a, b])


def witness_table(raw, name):
    sp, NR, NE, allt = load(raw, name)
    allf = np.vstack([inv(sp[k], NR) for k in ("train", "valid", "test")])
    allf = allf[np.argsort(allf[:, 3], kind="stable")]
    te = inv(sp["test"], NR); te = te[np.argsort(te[:, 3], kind="stable")]
    last, cnt, act = {}, defaultdict(int), defaultdict(int)
    nb = defaultdict(set); seen = set()
    n = len(te); L = np.zeros(n, np.int8); A = np.full(n, -1, np.int64); C = np.zeros(n, np.int64); S = np.zeros(n, np.int64)
    i = 0
    for q in range(n):
        s, r, o, t = (int(x) for x in te[q])
        while i < len(allf) and allf[i, 3] < t:
            a, b, c, d = (int(x) for x in allf[i])
            if last.get((a, b, c)) != d:
                cnt[(a, b, c)] += 1
            last[(a, b, c)] = d; act[a] += 1; nb[a].add(c); seen.add(a); seen.add(c); i += 1
        S[q] = act[s]
        if (s, r, o) in last:
            L[q], A[q], C[q] = 3, t - last[(s, r, o)], cnt[(s, r, o)]
        elif o in nb[s]:
            L[q] = 2
        elif any(o in nb[x] for x in nb[s]):
            L[q] = 1
        else:
            L[q] = 0 if o in seen else -1
    return dict(te=te, level=L, age=A, count=C, act=S, NR=NR, NE=NE, times=allt)


def _demean2(y, g1, g2, it=50, tol=1e-10):
    """Remove two sets of fixed effects (alternating projections). y: (n, k)."""
    y = y.copy(); n1, n2 = g1.max() + 1, g2.max() + 1
    c1 = np.bincount(g1, minlength=n1).astype(float); c2 = np.bincount(g2, minlength=n2).astype(float)
    for _ in range(it):
        prev = y.copy()
        for g, c, m in ((g1, c1, n1), (g2, c2, n2)):
            for j in range(y.shape[1]):
                y[:, j] -= (np.bincount(g, weights=y[:, j], minlength=m) / np.maximum(c, 1))[g]
        if np.abs(y - prev).max() < tol:
            break
    return y


def _codes(x):
    return np.unique(x, return_inverse=True)[1]


def slopes(rr, la, lc, lact, rel, day, cbin, abin, sel):
    """marginal, joint, matched age slopes (x100) on the rows `sel` (a boolean or index array, may repeat)."""
    y, x = rr[sel], la[sel]
    marg = np.polyfit(x, y, 1)[0]
    g1, g2 = _codes(rel[sel]), _codes(day[sel])
    M = _demean2(np.c_[y, x, lc[sel], lact[sel]], g1, g2)
    b = np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
    st = _codes(rel[sel] * 10000 + cbin[sel] * 10 + abin[sel])
    ns = st.max() + 1
    w = np.bincount(st, minlength=ns).astype(float)
    mx = np.bincount(st, x, ns) / np.maximum(w, 1); my = np.bincount(st, y, ns) / np.maximum(w, 1)
    dx, dy = x - mx[st], y - my[st]
    sxx = np.bincount(st, dx * dx, ns); sxy = np.bincount(st, dx * dy, ns)
    matched = sxy.sum() / sxx.sum()   # pooled within-stratum OLS = slope with stratum fixed effects (all strata)
    return 100 * marg, 100 * b[0], 100 * matched


def cv_mse(rr, la, day, folds=5, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(day); f = rng.permutation(len(u)) % folds
    fold = f[np.searchsorted(u, day)]
    out = {"lin": 0.0, "piecewise": 0.0, "sat": 0.0}
    from scipy.optimize import curve_fit
    for k in range(folds):
        tr, va = fold != k, fold == k
        x, y = la[tr], rr[tr]
        p = np.polyfit(x, y, 1); out["lin"] += np.sum((np.polyval(p, la[va]) - rr[va]) ** 2)
        h = np.median(x); X = np.c_[np.ones_like(x), x, np.maximum(x - h, 0)]
        bb = np.linalg.lstsq(X, y, rcond=None)[0]
        out["piecewise"] += np.sum((np.c_[np.ones(va.sum()), la[va], np.maximum(la[va] - h, 0)] @ bb - rr[va]) ** 2)
        fsat = lambda z, a, b, c: a + b * np.exp(-c * z)
        try:
            ps, _ = curve_fit(fsat, x, y, p0=(0.2, 0.6, 0.3), maxfev=20000)
        except Exception:  # noqa: BLE001
            ps = (y.mean(), 0.0, 0.0)
        out["sat"] += np.sum((fsat(la[va], *ps) - rr[va]) ** 2)
    return {k: v / len(rr) for k, v in out.items()}


def analyse(W, models, n_boot=300, seed=0, age_unit=1):
    """models: dict name -> per-question RR aligned with W['te']. Returns a dict of results."""
    L = W["level"]; res = {"n": int(len(L)), "share": {int(k): float((L == k).mean()) for k in (3, 2, 1, 0, -1)}}
    m3 = L == 3
    a = np.maximum(W["age"][m3] // age_unit, 1)
    la = np.log2(a).astype(float); lc = np.log2(np.maximum(W["count"][m3], 1)).astype(float)
    lact = np.log2(1 + W["act"][m3]).astype(float)
    rel = W["te"][m3, 1]; day = W["te"][m3, 3]
    cbin = np.minimum(lc.astype(int), 8)
    q = np.quantile(lact, [0.25, 0.5, 0.75]); abin = np.searchsorted(q, lact)
    days = np.unique(day); dix = np.searchsorted(days, day)
    rows_of = [np.where(dix == k)[0] for k in range(len(days))]
    rng = np.random.default_rng(seed)
    B = [rng.integers(0, len(days), len(days)) for _ in range(n_boot)]
    for name, rr_all in models.items():
        rr_all = np.asarray(rr_all, float)
        r = {"MRR": 100 * rr_all.mean(), "level_mrr": {int(k): 100 * rr_all[L == k].mean() for k in (3, 2, 1, 0, -1) if (L == k).any()}}
        rr = rr_all[m3]
        r["slopes"] = slopes(rr, la, lc, lact, rel, day, cbin, abin, np.arange(len(rr)))
        bs = []
        for b in B:
            idx = np.concatenate([rows_of[k] for k in b])
            bs.append(slopes(rr, la, lc, lact, rel, day, cbin, abin, idx))
        bs = np.array(bs)
        r["ci"] = [[float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5))] for j in range(3)]
        r["cv_mse"] = cv_mse(rr, la, day)
        res[name] = r
    return res
