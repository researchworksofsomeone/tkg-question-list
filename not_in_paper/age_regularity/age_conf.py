"""Confound check: is the age slope a count effect? Slope of RR on log2(age) within strata of prior repeat count."""
import types, numpy as np, sys
ev = types.ModuleType("ev"); exec(compile(open("work/dglcheck/lh/evlib.py").read(), "evlib", "exec"), ev.__dict__)
raw = "work/dglcheck/lh/age/raw"
for name in sys.argv[1:]:
    D = ev.load_dataset(raw, name); NR = D["NR"]
    allf = np.vstack([ev.with_inverse(D["splits"][k], NR) for k in ("train", "valid", "test")])
    te = ev.with_inverse(D["splits"]["test"], NR); te = te[np.argsort(te[:, 3], kind="stable")]
    rr = np.load(f"work/dglcheck/lh/age/ev/{name}.npz")["test_full"]
    key = (allf[:, 0].astype(np.int64) * (2 * NR) + allf[:, 1]) * D["NE"] + allf[:, 2]
    qk = (te[:, 0].astype(np.int64) * (2 * NR) + te[:, 1]) * D["NE"] + te[:, 2]
    o = np.lexsort((allf[:, 3], key)); K, T = key[o], allf[o, 3]
    lo = np.searchsorted(K, qk, "left"); hi = np.searchsorted(K, qk, "right")
    age = np.full(len(te), -1); cnt = np.zeros(len(te), int)
    for i in range(len(te)):
        if hi[i] > lo[i]:
            j = np.searchsorted(T[lo[i]:hi[i]], te[i, 3])
            if j > 0:
                age[i] = te[i, 3] - T[lo[i] + j - 1]; cnt[i] = len(np.unique(T[lo[i]:lo[i] + j]))
    m = age > 0
    print(name)
    for a, b in ((1, 1), (2, 3), (4, 10), (11, 30), (31, 10**9)):
        k = m & (cnt >= a) & (cnt <= b)
        if k.sum() > 200:
            s, c = np.polyfit(np.log2(age[k]), rr[k], 1)
            print(f"  prior repeats {a}-{b if b < 10**9 else 'inf'}: n={k.sum()}, MRR {100*rr[k].mean():.1f}, slope/doubling {100*s:+.2f}")
    # joint regression
    X = np.c_[np.log2(age[m]), np.log2(cnt[m]), np.ones(m.sum())]
    beta = np.linalg.lstsq(X, rr[m], rcond=None)[0]
    print(f"  joint fit: {100*beta[0]:+.2f} per age doubling, {100*beta[1]:+.2f} per count doubling")
