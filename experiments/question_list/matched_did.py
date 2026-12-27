"""The list's value on the SAME questions, trained and tested on original against one-row ICEWS14 .
delta_mirror = (original list - original strict) - (one-row list - one-row strict), per question, paired; 95% intervals from 10,000
resamples of the 31 test days, all four runs resampled together. Also the share of the original gain that disappears.
Seeds 0 and 1; three_seeds.py covers all seeds and gives the change with the opposite sign (after minus before), as in Table 9 of the paper.
Reads saved per-question ranks only. usage: matched_did.py [OUT_JSON]"""
import sys, json, numpy as np
L = "work/lcl/"; NR = 230; NINE8 = [1, 4, 5, 12, 17, 19, 27, 114]
import glob
def find(pat):
    f = sorted(glob.glob(L + "live*/" + pat)); assert f, pat; return f[0]
def load(f):
    z = np.load(f); q = z["test_question"].astype(np.int64).copy(); q[:, 3] = np.unique(q[:, 3], return_inverse=True)[1]; assert q[:, 3].max() == 30
    return {tuple(k): v for k, v in zip(q.tolist(), 100 / z["test_rank"].astype(float))}
F = {"LogCL s0": [find(f"logcl_question_list_seed0__arrays__logcl_{a}_seed0.npz") for a in ("released", "strict")] + [find(f"logcl_part2b__arrays__logcl_one_{a}_seed0.npz") for a in ("released", "strict")],
     "Re-Temp s0": [find(f"listmodels__arrays__retemp_{d}_{a}_seed0.npz") for d in ("orig", "one") for a in ("released", "strict")],
     "Re-Temp s1": [find(f"listmodels*__arrays__retemp_orig_{a}_seed1.npz") for a in ("released", "strict")] + [find(f"listmodels3__arrays__retemp_one_{a}_seed1.npz") for a in ("released", "strict")]}
I = np.random.default_rng(0).integers(0, 31, (10000, 31)); out = {}
for m, fs in F.items():
    D = [load(f) for f in fs]; K = sorted(set(D[0]) & set(D[1]) & set(D[2]) & set(D[3])); q = np.array(K)
    X = np.array([[d[k] for k in K] for d in D]); n8 = np.isin(q[:, 1] % NR, NINE8)
    print(f"{m}: {len(K)} matched of {len(D[2])} one-row and {len(D[0])} original questions")
    for nm, k in (("all", n8 | ~n8), ("mirrored relations", n8), ("other relations", ~n8)):
        c = np.bincount(q[k, 3], minlength=31); S = np.array([np.bincount(q[k, 3], x[k], 31) for x in X]); B = S[:, I].sum(2) / c[I].sum(1)
        g = lambda v: (v[0] - v[1], v[2] - v[3], v[0] - v[1] - v[2] + v[3], 100 * (1 - (v[2] - v[3]) / (v[0] - v[1])))
        p, b = g(X[:, k].mean(1)), g(B); ci = [np.percentile(x, [2.5, 97.5]) for x in b]
        out[f"{m} | {nm}"] = dict(n=int(k.sum()), mrr=X[:, k].mean(1).tolist(), point=list(map(float, p)), ci=[list(map(float, x)) for x in ci])
        print(f"   {nm:19s} n={k.sum():6d}  MRR {np.round(X[:, k].mean(1), 2)}  " + "  ".join(f"{t} {v:+.2f} [{l:.2f}, {h:.2f}]" for t, v, (l, h) in zip(("gain orig", "gain one-row", "DIFF", "% gone"), p, ci) if nm != "other relations" or t != "% gone"))
if len(sys.argv) > 1: json.dump(out, open(sys.argv[1], "w"), indent=1)
