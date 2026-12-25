"""Derived conditioning of a frozen strict network on the day's question list (run log #162). Train and valid only.
usage: derived.py SEED OUT   (env DS, NT, EP)"""
import sys; sys.path.insert(0, "experiments/one_row_and_small_network")
sys.argv = [sys.argv[0], "strict"] + sys.argv[1:]
from queryset import *                                      # trains the strict arm; N holds its best-epoch weights
torch.save(N.state_dict(), OUT + ".pt"); N.eval()
C = np.zeros((NR, NR)); by = {}
F0 = np.unique(tr[tr[:, 1] < NR], axis=0)
for s, r, o, t in F0: by.setdefault((t, s, o), []).append(r)
for (t, s, o), rs in by.items():
    if s != o:
        for r in rs:
            for q in by.get((t, o, s), ()): C[r, q] += 1
Nr = np.bincount(F0[:, 1], minlength=NR); base = C.sum(0) / Nr.sum()
rho = (C + 20 * base * .5) / (Nr[:, None] + 20); rho[rho < .01] = 0; rho = np.minimum(rho, .95)
raw = C / np.maximum(Nr[:, None], 1); dup = (raw.max(1) >= .95) & (Nr >= 20); log("relations with a fixed same-day reverse", int(dup.sum()), np.flatnonzero(dup).tolist())
EW = [np.zeros((NE, NR)), np.zeros((NE, NR))]; prev = [np.zeros((NE, NR), bool)] * 2
rr = {k: np.zeros(n2 - n1) for k in ("strict", "derived", "placebo")}; i = 0
while i < n2:
    t = Q[i, 3]; j = i
    while j < n2 and Q[j, 3] == t: j += 1
    for d in (0, 1):
        ix = i + np.flatnonzero((Q[i:j, 1] >= NR) == bool(d)); M = np.zeros((NE, NR), bool); M[Q[ix, 0], Q[ix, 1] - d * NR] = 1
        if i >= n1:
            act = EW[d].sum(1); sh = EW[d].sum(0) / EW[d].sum(); pi = np.clip((EW[d] + .2 * np.outer(act + .01, sh)) / 1.2, 1e-4, .95); up = (1 - pi) / pi; B = {}
            for r in np.unique(Q[ix, 1]) - d * NR:
                k = np.flatnonzero(rho[r]); p = rho[r, k]; a, b_ = np.log1p(p * up[:, k]), np.log1p(-p); B[r] = [np.where(m[:, k], a, b_).sum(1) for m in (M, prev[d])]
            for c in range(0, len(ix), 512):
                x = ix[c:c + 512]
                with torch.no_grad(): L = F.log_softmax(N(QT[x], x).double(), 1).numpy()
                for k, q in enumerate(x):
                    s, r, o, _ = Q[q]; f = truth[(s, r, t)]
                    for nm, w in (("strict", None), ("derived", 0), ("placebo", 1)):
                        y = L[k].copy()
                        if w is not None: e = B[r - d * NR][w]; v0 = y[s]; y = y + e; y[s] = v0
                        v = y[o]; assert np.isfinite(v); rr[nm][q - n1] = 1 / (1 + (y > v).sum() - (y[f] > v).sum() + ((y == v).sum() - (y[f] == v).sum()) / 2)
        prev[d] = M; EW[d] = .95 * EW[d] + .05 * M
    i = j
day = Q[n1:n2, 3]; u, dn = np.unique(day, return_inverse=True); I = np.random.default_rng(0).integers(0, len(u), (2000, len(u))); is8 = dup[Q[n1:n2, 1] % NR]
def ci(x, m): S, W = np.bincount(dn[m], x[m], len(u)), np.bincount(dn[m], minlength=len(u)); b = S[I].sum(1) / W[I].sum(1); return [round(100 * v, 2) for v in (x[m].mean(), *np.percentile(b, [2.5, 97.5]))]
al = np.ones(n2 - n1, bool); assert abs(100 * rr["strict"].mean() - RES["strict"]["valid"]) < .05
for nm in rr:
    np.save(OUT + f".{nm}.rr.npy", rr[nm]); RES[nm + "_all"] = round(100 * rr[nm].mean(), 2); g = rr[nm] - rr["strict"]
    RES[nm + "_gain"] = dict(all=ci(g, al), other=ci(g, ~is8), **({"dup": ci(g, is8)} if is8.any() else {})); log(nm, RES[nm + "_all"], RES[nm + "_gain"])
RES["dup_share"] = float(is8.mean()); save(); log("dup share", is8.mean())
