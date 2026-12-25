"""Rule (c) of run log #222, written before any DyHist result exists. Released minus strict on the ICEWS14 test set (both directions, ties half):
at least 3 MRR, and at least 70% of it in the nine relations mirrored at >= 0.90 in the training rows. Day-block bootstrap, 4,000 draws.
usage: analyse_dyhist.py ARRAYS_DIR ICEWS14_DATA_DIR"""
import sys, numpy as np
from collections import defaultdict
D, B = sys.argv[1], sys.argv[2]
tr = np.unique(np.loadtxt(B + "/train.txt", dtype=np.int64)[:, :4], axis=0); NR = int(open(B + "/stat.txt").read().split()[1])
P, n, hit = defaultdict(set), defaultdict(int), defaultdict(int)
for s, r, o, d in tr.tolist(): P[s, o, d].add(r); n[r] += 1
for s, r, o, d in tr.tolist():
    for x in P.get((o, s, d), ()): hit[r, x] += 1
nine = sorted({r for (r, x), h in hit.items() if n[r] >= 20 and h / n[r] >= .9}); assert len(nine) == 9, nine
a, b = (np.load(f"{D}/dyhist_orig_{x}_seed0.npz") for x in ("released", "strict"))
q = a["test_question"]; assert np.array_equal(q, b["test_question"])
x, y = 1 / a["test_rank"], 1 / b["test_rank"]; d, m = x - y, np.isin(q[:, 1] % NR, nine); obj = q[:, 1] < NR
t = np.unique(q[:, 3], return_inverse=True)[1]; T = t.max() + 1; I = np.random.default_rng(0).integers(0, T, (4000, T))
S = lambda w: np.bincount(t, w, T)[I].sum(1)
print(f"test questions {len(q)}, days {T}, share in the nine relations {100 * m.mean():.1f}%")
for nm, k in (("both directions", obj | ~obj), ("object direction", obj), ("nine relations", m), ("other relations", ~m)):
    c = 100 * S(d * k) / S(1. * k); print(f"{nm:17s} released {100 * x[k].mean():.2f} strict {100 * y[k].mean():.2f} gain {100 * d[k].mean():+.2f} [{np.percentile(c, 2.5):.2f}, {np.percentile(c, 97.5):.2f}]")
g, sh = 100 * d.mean(), 100 * d[m].sum() / d.sum(); c = 100 * S(d * m) / S(d)
print(f"share of the gain in the nine relations {sh:.0f}% [{np.percentile(c, 2.5):.0f}, {np.percentile(c, 97.5):.0f}]")
print("RULE (c):", "PASS" if g >= 3 and sh >= 70 else "FAIL", f"(gain {g:.2f}, needs 3; share {sh:.0f}%, needs 70)")
