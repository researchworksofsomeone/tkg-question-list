"""Published order on original and one-copy ICEWS14 (run log #177, #181): list models as released minus CognTKE, by-day bootstrap.
Reads the downloaded bucket files. usage: reversal.py LIST_NPZ[,..] COGNTKE_NPZ[,..]"""
import sys, numpy as np
S8 = [1, 4, 5, 12, 17, 19, 27, 114]; I = np.random.default_rng(0).integers(0, 31, (4000, 31))
def load(f):
    z = np.load(f); c = "test_query" in z.files
    q = z["test_query" if c else "test_question"].astype(np.int64).copy(); r = z["test_rank_ties_half" if c else "test_rank"].astype(float)
    q[:, 3] = np.unique(q[:, 3], return_inverse=True)[1]; assert q[:, 3].max() == 30
    o = np.lexsort(q.T[::-1]); return q[o], 1 / r[o]
for a in sys.argv[1].split(","):
    for b in sys.argv[2].split(","):
        (q, x), (p, y) = load(a), load(b); assert (q == p).all(), "different questions"; d = x - y; m = np.isin(q[:, 1] % 230, S8)
        print(a.split("__")[-1][:-4], "-", b.split("__")[-1][:-4], "| %.2f vs %.2f" % (100 * x.mean(), 100 * y.mean()))
        for n, k in (("all", m | ~m), ("8", m), ("other", ~m)):
            s, w = np.bincount(q[k, 3], d[k], 31), np.bincount(q[k, 3], minlength=31); c = s[I].sum(1) / w[I].sum(1)
            print("   %-5s %+.2f [%.2f, %.2f]" % (n, 100 * d[k].mean(), *(100 * np.percentile(c, [2.5, 97.5]))))
