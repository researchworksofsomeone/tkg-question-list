"""No training at all: one fixed ranking rule, scored with history alone, with yesterday's list and with the forecast day's list.
Written independently, fixed before the first run, nothing tuned.
History rule for (s, r, ?): latest day (s, r, c) was seen, then latest day (s, any relation, c) was seen, then how often c was an answer to r.
List rule: if r has a mirror relation r' (rate >= 0.90 with >= 20 facts in the TRAINING rows), candidates that are asked about under r'
on the list come first, in the history order. Directions are kept apart. Time-aware filter, ties count half, all test questions, both directions.
usage: rule_check.py [OUT_JSON]"""
import sys, json, numpy as np
from collections import defaultdict
B = "work/nng/work/data/raw/data/"; out = {}
for ds in ("ICEWS14s", "ICEWS18", "ICEWS05-15"):
    X = {n: np.loadtxt(B + ds + f"/{n}.txt", dtype=np.int64)[:, :4] for n in ("train", "valid", "test")}
    NE, NR = map(int, open(B + ds + "/stat.txt").read().split()[:2]); P, cnt, hit = defaultdict(set), defaultdict(int), defaultdict(int)
    tr = np.unique(X["train"], axis=0)
    for s, r, o, d in tr.tolist(): P[s, o, d].add(r)
    for s, r, o, d in tr.tolist():
        cnt[r] += 1
        for x in P.get((o, s, d), ()): hit[r, x] += 1
    mir = {r: x for (r, x), h in hit.items() if cnt[r] >= 20 and h / cnt[r] >= .9}; assert len(mir) == 9, mir
    A = np.concatenate([X[n] for n in ("train", "valid", "test")]); days = np.unique(A[:, 3]); T = set(X["test"][:, 3].tolist())
    sro, so, pop, prev = defaultdict(dict), defaultdict(dict), np.zeros((2 * NR, NE)), None; R = []; order = np.argsort(A[:, 3], kind="stable"); A = A[order]
    cut = np.searchsorted(A[:, 3], days)
    for i, d in enumerate(days):
        x = np.unique(A[cut[i]:(cut[i + 1] if i + 1 < len(days) else len(A))][:, :3], axis=0); two = (x, np.c_[x[:, 2], x[:, 1] + NR, x[:, 0]])
        lists = []
        for y in two:
            l = defaultdict(set)
            for s, r, _ in y.tolist(): l[r % NR].add(s)
            lists.append(l)
        if d in T:
            for k, y in enumerate(two):
                ans, sc = defaultdict(list), {}
                for s, r, o in y.tolist(): ans[s, r].append(o)
                for (s, r), os_ in ans.items():
                    v = pop[r] / (1 + pop[r].max())
                    for c, t in so.get((s, k), {}).items(): v[c] += 10. * t
                    for c, t in sro.get((s, r), {}).items(): v[c] += 1e6 * t
                    m = mir.get(r % NR); os_ = np.array(os_); V = [v]
                    for l in (prev[k], lists[k]):
                        w = v
                        if m is not None and l.get(m): w = v.copy(); w[list(l[m])] += 1e12
                        V.append(w)
                    row = []
                    for w in V:
                        z = np.sort(w); a = w[os_]; g, e = NE - np.searchsorted(z, a, "right"), np.searchsorted(z, a, "right") - np.searchsorted(z, a, "left")
                        row.append(1 / (1 + g - (a[None] > a[:, None]).sum(1) + (e - (a[None] == a[:, None]).sum(1)) / 2))
                    inp = [np.isin(os_, list(l.get(m, ()))) if m is not None else np.zeros(len(os_), bool) for l in (prev[k], lists[k])]
                    for j in range(len(os_)): R.append((i, k, m is not None, inp[0][j], inp[1][j], *(q[j] for q in row)))
        prev = lists
        for k, y in enumerate(two):
            for s, r, o in y.tolist(): sro[s, r][o] = i + 1; so[s, k][o] = i + 1; pop[r, o] += 1
    R = np.array(R, float); assert len(R) == 2 * len(np.unique(X["test"], axis=0)); t = np.unique(R[:, 0], return_inverse=True)[1]; n = t.max() + 1
    I = np.random.default_rng(0).integers(0, n, (5000, n)); M = 100 * R[:, 5:]; mm = R[:, 2] > 0; c = np.bincount(t, minlength=n); res = dict(mrr=M.mean(0).tolist())
    for nm, a, b in (("day list - history", 2, 0), ("day list - yesterday's list", 2, 1), ("yesterday's list - history", 1, 0)):
        e = M[:, a] - M[:, b]; s = np.bincount(t, e, n); q = np.percentile(s[I].sum(1) / c[I].sum(1), [2.5, 97.5]); res[nm] = [e.mean(), *q]
    f = mm & (R[:, 1] == 0); res["answer among mirror-relation subjects, forward, %"] = dict(yesterday=100 * R[f, 3].mean(), day=100 * R[f, 4].mean()); res["share mirrored %"] = 100 * mm.mean()
    out[ds] = res; print(ds, "MRR history %.2f, yesterday's list %.2f, day's list %.2f" % tuple(res["mrr"]), {k: np.round(v, 2).tolist() for k, v in res.items() if k != "mrr" and not isinstance(v, dict)}, res["answer among mirror-relation subjects, forward, %"], flush=True)
if len(sys.argv) > 1: json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)
