"""DyHist against CognTKE on one-row ICEWS14, and on the original data over the kept questions (#233)."""
import numpy as np
D = "results/list_controls/"; C = "work/lcl/liveC/cogntke_onecopy__arrays__cogntke_ICEWS14_one_seed%d_best.npz"; NR = 230
def m(q, r):
    q = q.astype(int).copy(); q[:, 3] = np.unique(q[:, 3], return_inverse=True)[1]; x = {tuple(a): 100 / b for a, b in zip(q.tolist(), r.astype(float))}; assert len(x) == len(q); return x
def dy(p): z = np.load(D + p); return m(z["test_question"], z["test_rank"])
def co(p): z = np.load(p); return m(z["test_query"], z["test_rank_ties_half"])
def show(n, a, b, K):
    K = sorted(K); t = np.array([k[3] for k in K]); T = t.max() + 1; d = np.array([a[k] - b[k] for k in K]); I = np.random.default_rng(0).integers(0, T, (4000, T))
    c = np.bincount(t, d, T)[I].sum(1) / np.bincount(t, minlength=T)[I].sum(1)
    print(f"{n:62s} n {len(K):6d}  {np.mean([a[k] for k in K]):.2f} - {np.mean([b[k] for k in K]):.2f} = {d.mean():+.2f} [{np.percentile(c, 2.5):.2f}, {np.percentile(c, 97.5):.2f}]")
o = {a: dy(f"two/arrays/dyhist_one_{a}_seed0.npz") for a in ("released", "strict")}; g = {a: dy(f"dyhist/dyhist_orig_{a}_seed0.npz") for a in o}
c = [co(C % s) for s in (0, 1)]; c2 = co("work/dumps/cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz"); one = set(o["released"]); assert one == set(c[0]) == set(c[1]); assert set(g["released"]) == set(c2)
for s in (0, 1):
    for a in o: show(f"one-row: DyHist {a} - CognTKE one-row seed {s}", o[a], c[s], one)
K = one & set(c2); print("one-row questions", len(one), "also in the original", len(K))
for a in o: show(f"original data: DyHist {a} - CognTKE seed 2, kept questions", g[a], c2, K); show(f"original data: DyHist {a} - CognTKE seed 2, all", g[a], c2, set(c2))
show("list gain on kept questions, original training", g["released"], g["strict"], K); show("list gain on kept questions, one-row training", o["released"], o["strict"], K)
def rv(k): s, r, x, t = k; return (s, x, t) if r < NR else (x, s, t)
S = {rv(k) for k in one}; H = {k for k in one if (rv(k)[1], rv(k)[0], k[3]) in S and k[0] != k[2]}; print("reverse still asked", len(H), round(100 * len(H) / len(one), 1))
show("one-row gain, reverse still asked", o["released"], o["strict"], H); show("one-row gain, others", o["released"], o["strict"], one - H)
tot = sum(o["released"][k] - o["strict"][k] for k in one); print("share", round(100 * sum(o["released"][k] - o["strict"][k] for k in H) / tot))
