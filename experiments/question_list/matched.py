"""Matched settings, written independently of verification/recompute_09.py.
Compares models only through per-day sums, so it does not depend on how questions are ordered inside a day."""
import numpy as np
L = "work/lcl/"; D = "work/dumps/"; G = "work/fs/g/"; B = "work/nng/work/data/raw/data/"
def lst(f):                                                   # list-model file -> relation-level arrays
    z = np.load(L + f); q = z["test_question"].astype(np.int64); q[:, 3] = np.unique(q[:, 3], return_inverse=True)[1]
    return q, 100 / z["test_rank"].astype(float)
def day(t, x): return np.bincount(t, x), np.bincount(t).astype(float)
def boot(sa, na, sb, nb):
    assert (na == nb).all(); n = len(na); I = np.random.default_rng(0).integers(0, n, (5000, n)); d = sa - sb
    lo, hi = np.percentile(d[I].sum(1) / na[I].sum(1), [2.5, 97.5]); return f"{d.sum()/na.sum():+.2f} [{lo:.2f}, {hi:.2f}]"
def cog(f):
    z = np.load(D + f); return day(np.unique(z["test_query"][:, 3], return_inverse=True)[1], 100 / z["test_rank_ties_half"])
def freq(s):
    z = np.load(D + f"bestofk_audit__arrays__freqdiff_ICEWS18_seed{s}.npz"); e = np.repeat(np.arange(len(z["n"])), z["n"]); o = np.argsort(np.argsort(z["qtime"]))
    x = 100 / z["FR"][0].astype(float); k = len(x) // len(e); assert len(x) == k * len(e), (len(x), len(e))
    return day(o[np.repeat(np.arange(len(z["n"])), z["n"] * k)], x)
def small(ds, a, s):
    t = np.loadtxt(B + ds + "/test.txt", dtype=np.int64)[:, 3]; t = np.unique(np.sort(np.concatenate([t, t])), return_inverse=True)[1]
    return day(t, 100 * np.load(G + f"{ds}_{a}_{s}.json.test_rr.npy"))
P = {("LogCL", "ICEWS14s"): "live/logcl_question_list_seed0__arrays__logcl_%s_seed0.npz", ("Re-Temp", "ICEWS14s"): "liveL/listmodels__arrays__retemp_orig_%s_seed0.npz",
     ("LogCL", "ICEWS18"): "liveN/listmodels3__arrays__logcl_i18_%s_seed0.npz", ("Re-Temp", "ICEWS18"): "liveM/listmodels2__arrays__retemp_i18_%s_seed0.npz",
     ("Re-Temp", "ICEWS05-15"): "liveM/listmodels2__arrays__retemp_i0515_%s_seed0.npz"}
free = {"ICEWS14s": {"CognTKE s2": cog("cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz")}, "ICEWS18": {f"FreqDiff s{s}": freq(s) for s in (1, 2, 3)},
        "ICEWS05-15": {"CognTKE s0": cog("cogntke_0515_seed0__arrays__cogntke_ICEWS05-15_seed0_best.npz")}}
for (m, ds), f in P.items():
    q, x = lst(f % "released"); p, y = lst(f % "strict"); assert (q == p).all(); t = q[:, 3]; a, b = day(t, x), day(t, y)
    print(f"\n{m} {ds}: list {x.mean():.2f}, no list {y.mean():.2f}")
    for n, z in free[ds].items(): print(f"  minus {n} ({z[0].sum()/z[1].sum():.2f}): list {boot(*a, *z)} | no list {boot(*b, *z)}")
    for s in (0, 1):
        u, v = small(ds, "indep", s), small(ds, "strict", s)
        print(f"  small network s{s} {u[0].sum()/u[1].sum():.2f}/{v[0].sum()/v[1].sum():.2f} | model minus small: both list {boot(*a, *u)}, neither {boot(*b, *v)}, only model has it {boot(*a, *v)}")
    nr = q[:, 1].max() // 2 + 1; nr = len(open(B + ds + "/relation2id.txt").read().strip().split("\n")); H = {(s, o, d, r >= nr) for s, r, o, d in q.tolist()}
    g = np.array([(o, s, d, r >= nr) in H for s, r, o, d in q.tolist()]); e = x - y
    print(f"  reverse fact asked that day, same direction: {100*g.mean():.0f}% of questions, gain {e[g].mean():+.2f}; all others {e[~g].mean():+.2f}; share {100*e[g].sum()/e.sum():.0f}%")
