"""LogCL on one-row ICEWS18, seed 0: the same questions with the reverse kept (control) and removed. usage: common_reverse.py ARRAYS_DIR"""
import sys, numpy as np
D = sys.argv[1] + "/"; W = "results/list_controls/refix/logcl_"
def day(q): return np.unique(q[:, 3], return_inverse=True)[1]
def load(a, b, r="test_rank", q="test_question"):
    a, b = np.load(a), np.load(b); assert np.array_equal(a[q], b[q]); return a[q].astype(int), 100 / a[r], 100 / b[r]
S = {"one-row": load(W + "one18_released_seed0.npz", W + "one18_strict_seed0.npz", "ours", "question")}
for k, u in (("no reverses", "norev18"), ("control", "norev18ctrl")): S[k] = load(D + f"logcl_{u}_released_seed0.npz", D + f"logcl_{u}_strict_seed0.npz")
R = (S["one-row"][0][:, 1].max() + 1) // 2; print("relations", R)
def rows(q):
    f = q[:, 1] < R; a = np.where(f, q[:, 0], q[:, 2]); b = np.where(f, q[:, 2], q[:, 0]); return a, b, day(q)
def has_rev(q):
    a, b, t = rows(q); s = set(zip(a, b, t)); return np.array([(y, x, z) in s and x != y for x, y, z in zip(a, b, t)])
H = {k: has_rev(v[0]) for k, v in S.items()}; print("share of questions with a same-day reverse", {k: round(100 * h.mean(), 1) for k, h in H.items()})
key = {k: [tuple(z) for z in np.c_[v[0][:, :3], day(v[0])].tolist()] for k, v in S.items()}
ix = {k: {z: i for i, z in enumerate(v)} for k, v in key.items()}; print("duplicate questions", {k: len(key[k]) - len(ix[k]) for k in key})
C = [z for z in ix["one-row"] if all(z in ix[k] for k in ix)]; I = {k: np.array([ix[k][z] for z in C]) for k in ix}
t = np.array([z[3] for z in C]); T = t.max() + 1; B = np.random.default_rng(0).integers(0, T, (4000, T)); h1 = H["one-row"][I["one-row"]]; hc = H["control"][I["control"]]
def show(n, d, m):
    c = np.bincount(t[m], d[m], T)[B].sum(1) / np.bincount(t[m], minlength=T)[B].sum(1); print(f"{n:58s} n {m.sum():6d} {d[m].mean():+.2f} [{np.percentile(c, 2.5):.2f}, {np.percentile(c, 97.5):.2f}]")
g = {k: (S[k][1] - S[k][2])[I[k]] for k in S}
for nm, m in (("reverse in one-row and control data", h1 & hc), ("no reverse in any version", ~h1)):
    print("COMMON QUESTIONS:", nm)
    for k in g: show("  list gain, " + k, g[k], m)
    show("  control minus no reverses", g["control"] - g["no reverses"], m)
    for k in S: print(f"    {k}: with {S[k][1][I[k]][m].mean():.2f} without {S[k][2][I[k]][m].mean():.2f}")
