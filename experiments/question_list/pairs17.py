"""List models against history-only models, the pairs PAIRS13.txt lacks: DyHist on ICEWS14, Re-Temp on GDELT. Same day-block bootstrap (5,000 resamples of test days; GDELT: 15-minute steps)."""
import numpy as np
P = ""; src = open(P + "experiments/question_list/pairs13.py").read(); exec(src[:src.index("A = {")])
def ours(f): z = np.load(P + "results/list_controls/" + f); return day(np.unique(z["test_question"][:, 3], return_inverse=True)[1], 100 / z["test_rank"].astype(float))
out = []
def pairs(ds, m, a, b, F):
    for n, z in F.items():
        s = f"{ds:10s} {m:8s} - {n:12s} ({z[0].sum()/z[1].sum():.2f}) | list {boot(*a, *z)} | no list {boot(*b, *z)}"; print(s); out.append(s)
pairs("ICEWS14", "DyHist", ours("dyhist/dyhist_orig_released_seed0.npz"), ours("dyhist/dyhist_orig_strict_seed0.npz"),
      {"CognTKE s2": cog("cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz"), **{f"{n} s{s}": bok(n, "ICEWS14", s) for n in ("freqdiff", "nadex") for s in (1, 2, 3)}})
g = "listcontrols_retemp__arrays__retemp_gdelt_%s_seed0.npz"
pairs("GDELT", "Re-Temp", ours(g % "released"), ours(g % "strict"), {f"freqdiff s{s}": bok("freqdiff", "GDELT", s) for s in (1, 2, 3, 2026)})
import pickle
z = pickle.load(open(D + "closure_experts__freqdiff__ICEWS05-15.pkl", "rb"))["test"]; x = 100 / z["frank"].astype(float)
(q, u), (p_, v) = (lst("liveM/listmodels2__arrays__retemp_i0515_%s_seed0.npz" % a) for a in ("released", "strict"))
pairs("ICEWS05-15", "Re-Temp", day(q[:, 3], u), day(p_[:, 3], v), {"freqdiff s2026": day(np.unique(z["t"], return_inverse=True)[1], x)})
open(P + "PAIRS17_INTERVALS.txt", "w").write("\n".join(out) + "\n")
