"""All list-model against history-only-model pairs, with and without the list. Per-day sums only, so question order does not matter."""
import re, numpy as np
src = open("experiments/question_list/matched.py").read(); exec(src[:src.index("P = {")])
def bok(nm, ds, s):
    z = np.load(D + f"bestofk_audit__arrays__{nm}_{ds}_seed{s}.npz"); o = np.argsort(np.argsort(z["qtime"])); x = 100 / z["FR"][0].astype(float); k = len(x) // z["n"].sum()
    return day(o[np.repeat(np.arange(len(z["n"])), z["n"] * k)], x)
A = {"LogCL": {"ICEWS14": "live/logcl_question_list_seed0__arrays__logcl_%s_seed0.npz", "ICEWS18": "liveN/listmodels3__arrays__logcl_i18_%s_seed0.npz"},
     "Re-Temp": {"ICEWS14": "liveL/listmodels__arrays__retemp_orig_%s_seed0.npz", "ICEWS18": "liveM/listmodels2__arrays__retemp_i18_%s_seed0.npz", "ICEWS05-15": "liveM/listmodels2__arrays__retemp_i0515_%s_seed0.npz"}}
F = {"ICEWS14": {"CognTKE s2": cog("cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz")}, "ICEWS18": {}, "ICEWS05-15": {"CognTKE s0": cog("cogntke_0515_seed0__arrays__cogntke_ICEWS05-15_seed0_best.npz")}}
for ds in ("ICEWS14", "ICEWS18"):
    for nm in ("freqdiff", "nadex"):
        for s in (1, 2, 3): F[ds][f"{nm} s{s}"] = bok(nm, ds, s)
for ds in F:
    for m in A:
        if ds not in A[m]: continue
        (q, x), (p, y) = lst(A[m][ds] % "released"), lst(A[m][ds] % "strict"); a, b = day(q[:, 3], x), day(q[:, 3], y)
        for n, z in F[ds].items(): print(f"{ds:10s} {m:8s} - {n:12s} ({z[0].sum()/z[1].sum():.2f}) | list {boot(*a, *z)} | no list {boot(*b, *z)}")
for n, v in (("FreqDiff mean", 48.28), ("NADEx mean", 41.16)): print("ICEWS05-15 Re-Temp -", n, "| list %+.2f | no list %+.2f (means only)" % (56.20 - v, 44.92 - v))
