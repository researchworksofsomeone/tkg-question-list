"""DyHist, three seeds, against CognTKE and FreqDiff: values for Tables 14 and 15 (original, kept questions, one-row, inside and outside the nine relations).
The baseline scores in work/dumps/ and work/lcl/liveC/ are not in this release (README, Section 4)."""
import numpy as np, pickle
L = "results/list_controls/"; D = "work/dumps/"; NR = 230; N8 = [1, 4, 5, 12, 17, 19, 27, 114]
nz = lambda q: np.c_[q[:, :3], np.unique(q[:, 3], return_inverse=True)[1]].astype(int)
def dic(q, v): return dict(zip(map(tuple, nz(np.asarray(q)).tolist()), v))
def dy(k, a, s):
    z = np.load(L + (f"dyhist/dyhist_orig_{a}_seed0.npz" if (k, s) == ("orig", 0) else f"two/arrays/dyhist_one_{a}_seed0.npz" if s == 0 else f"seeds/dyhist_{k}_{a}_seed{s}.npz")); return dic(z["test_question"], 100 / z["test_rank"].astype(float))
def show(n, a, b, K):
    K = sorted(K); t = np.array([k[3] for k in K]); T = t.max() + 1; d = np.array([np.mean([x[k] for x in a]) - np.mean([x[k] for x in b]) for k in K]); I = np.random.default_rng(0).integers(0, T, (4000, T))
    c = np.bincount(t, d, T)[I].sum(1) / np.bincount(t, minlength=T)[I].sum(1); print(f"{n:62s} n {len(K):6d} {d.mean():+.2f} [{np.percentile(c, 2.5):.2f}, {np.percentile(c, 97.5):.2f}]")
O = [dy("orig", "released", s) for s in range(3)]; R = [dy("one", "released", s) for s in range(3)]
z = np.load(D + "cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz"); c2 = dic(z["test_query"], 100 / z["test_rank_ties_half"].astype(float))
C = []
for s in (0, 1): z = np.load(f"work/lcl/liveC/cogntke_onecopy__arrays__cogntke_ICEWS14_one_seed{s}_best.npz"); C.append(dic(z["test_query"], 100 / z["test_rank_ties_half"].astype(float)))
E = pickle.load(open(D + "closure_ensemble__arrays__ensemble_ICEWS14.pkl", "rb"))["test_q"]
H = {"CognTKE s2": c2, **{f"FreqDiff {s}": dic(E, 100 / np.load(D + f"bestofk_audit__arrays__freqdiff_ICEWS14_seed{s}.npz")["FR"][0].astype(float)) for s in (1, 2, 3, 2026)}}
one, al = set(R[0]), set(c2); kept = one & al; nine = {k for k in al if k[1] % NR in N8}
for n, S in (("seed 0", [0]), ("seed 1", [1]), ("seed 2", [2]), ("mean", [0, 1, 2])):
    o, r = [O[s] for s in S], [R[s] for s in S]; show(f"{n}: original, all, minus CognTKE s2", o, [c2], al); show(f"{n}: original, kept questions, minus CognTKE s2", o, [c2], kept)
    for i in (0, 1): show(f"{n}: one-row, minus CognTKE one-row s{i}", r, [C[i]], one)
    for h in H: show(f"{n}: outside the nine, minus {h}", o, [H[h]], al - nine); show(f"{n}: on the nine, minus {h}", o, [H[h]], nine)
