"""Split 'all other questions' into: answer is on the day's same-direction list / answer is not on it.
Every number from saved per-question ranks; no training. 95% intervals: day bootstrap, 5000 draws, as in Figure 1(b)."""
import json, sys, numpy as np
L = "work/lcl/"; B = "work/nng/work/data/raw/data/"
P = [("LogCL", "ICEWS14", "live/logcl_question_list_seed0__arrays__logcl_%s_seed0.npz"), ("Re-Temp", "ICEWS14", "liveL/listmodels__arrays__retemp_orig_%s_seed0.npz"),
     ("LogCL", "ICEWS18", "liveN/listmodels3__arrays__logcl_i18_%s_seed0.npz"), ("Re-Temp", "ICEWS18", "liveM/listmodels2__arrays__retemp_i18_%s_seed0.npz"),
     ("Re-Temp", "ICEWS05-15", "liveM/listmodels2__arrays__retemp_i0515_%s_seed0.npz")]
def ci(t, e, m):
    t = np.unique(t, return_inverse=True)[1]; n = t.max() + 1; s, c = np.bincount(t[m], e[m], n), np.bincount(t[m], minlength=n)
    I = np.random.default_rng(0).integers(0, n, (5000, n)); return (e[m].mean(), *np.percentile(s[I].sum(1) / c[I].sum(1), [2.5, 97.5]))
out = []
for m, ds, f in P:
    a, b = np.load(L + f % "released"), np.load(L + f % "strict"); q = a["test_question"].astype(int); assert (q == b["test_question"]).all()
    x, y = 100 / a["test_rank"].astype(float), 100 / b["test_rank"].astype(float); e = x - y
    nr = len(open(B + ds.replace("ICEWS14", "ICEWS14s") + "/relation2id.txt").read().strip().split("\n"))
    H = {(s, o, d, r >= nr) for s, r, o, d in q.tolist()}; S = {(s, d, r >= nr) for s, r, o, d in q.tolist()}
    g = np.array([(o, s, d, r >= nr) in H for s, r, o, d in q.tolist()]); l = np.array([(o, d, r >= nr) in S for s, r, o, d in q.tolist()])
    assert l[g].all()
    for nm, k in (("reverse asked", g), ("other", ~g), ("other, answer on list", ~g & l), ("other, answer not on list", ~g & ~l)):
        v = ci(q[:, 3], e, k); out.append(dict(model=m, data=ds, group=nm, share=100 * k.mean(), loss=v, listed=x[k].mean(), hidden=y[k].mean()))
        print(f"{m:8s}{ds:11s}{nm:27s} share {100*k.mean():5.1f}%  with {x[k].mean():6.2f} without {y[k].mean():6.2f}  loss {v[0]:+6.2f} [{v[1]:.2f}, {v[2]:.2f}]")
json.dump(out, open(sys.argv[1], "w"), indent=1)
