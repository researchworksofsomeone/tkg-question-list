"""Rules A1, A2 and B1 of run log #229, written before any run. usage: analyse_two.py ARRAYS_DIR"""
import sys, numpy as np
D = sys.argv[1] + "/"; W = "results/list_controls/refix/logcl_"
def day(q): return np.unique(q[:, 3], return_inverse=True)[1]
def gain(a, b, r="test_rank", q="test_question"):
    a, b = np.load(a), np.load(b); assert np.array_equal(a[q], b[q]); return a[q].astype(int), 100 / a[r], 100 / b[r]
def show(nm, q, x, y, m=None):
    m = np.ones(len(q), bool) if m is None else m; t = day(q); T = t.max() + 1; I = np.random.default_rng(0).integers(0, T, (4000, T)); d = x - y
    c = np.bincount(t[m], d[m], T)[I].sum(1) / np.bincount(t[m], minlength=T)[I].sum(1)
    print(f"{nm:44s} n {m.sum():6d} with {x[m].mean():.2f} without {y[m].mean():.2f} gain {d[m].mean():+.2f} [{np.percentile(c, 2.5):.2f}, {np.percentile(c, 97.5):.2f}]"); return d[m].mean()
def pair(u): return gain(D + u.format("released"), D + u.format("strict"))
try:
    q, x, y = pair("dyhist_one_{}_seed0.npz"); g = show("B  DyHist, one-row ICEWS14", q, x, y); print("RULE B1:", "PASS" if g <= 1.82 else "FAIL", f"({g:.2f}, needs at most 1.82; {100 * (1 - g / 7.30):.0f}% of 7.30 gone)")
except FileNotFoundError: print("B: not finished")
try:
    S = {"one-row (known)": gain(W + "one18_released_seed0.npz", W + "one18_strict_seed0.npz", "ours", "question"),
         "no reverses": pair("logcl_norev18_{}_seed0.npz"), "control": pair("logcl_norev18ctrl_{}_seed0.npz")}
    G = {k: show("A  LogCL, " + k, *v) for k, v in S.items()}
    print("RULE A1:", "PASS" if G["no reverses"] <= .87 else "FAIL", f"({G['no reverses']:.2f}, needs at most 0.87)")
    print("RULE A2:", "PASS" if G["control"] >= 1.31 else "FAIL", f"({G['control']:.2f}, needs at least 1.31)")
    K = {k: [tuple(z) for z in np.c_[v[0][:, :3], day(v[0])].tolist()] for k, v in S.items()}; common = set.intersection(*map(set, K.values()))
    for k, v in S.items(): show("A  common questions, " + k, *v, np.array([z in common for z in K[k]]))
except FileNotFoundError: print("A: not finished")
