"""Three-way score fusion on ICEWS14-style data: ours (closure learner seed-0 candidates) + CognTKE (top-100 dump)
+ FreqDiff (top-500 dump, ids mapped by name as in lib_blend.freqdiff_id_maps). z-scored scores per question over
the union of candidates, weights on the simplex (step 0.1) fitted on VALID only, scored once on TEST.
Time-aware filtered MRR, ties half. Adds a 4th score: the text prior (text_prior.py). Usage: python3 fuse4.py COGN.npz CANDS.pkl FD.pkl RG_DATADIR FD_DATADIR TEXT.npz"""
import sys, os, pickle, itertools, numpy as np
from collections import defaultdict
Z = dict(np.load(sys.argv[1])); C = pickle.load(open(sys.argv[2], "rb")); F = pickle.load(open(sys.argv[3], "rb"))
RG, FDD = sys.argv[4], sys.argv[5]
TX = dict(np.load(sys.argv[6]))
exec(open("experiments/baselines_and_reference/lib_blend.py").read().split("def _blend_rows")[0],
     g := {"os": os, "np": np, "defaultdict": defaultdict})
e_map, r_map, NR, tix = g["freqdiff_id_maps"](FDD, RG)
filt = defaultdict(set)
for f in ("train", "valid", "test"):
    for line in open(f"{RG}/{f}.txt"):
        s, r, o, t = map(int, line.split()[:4]); t = tix[t]
        filt[(s, r, t)].add(o); filt[(o, r + NR, t)].add(s)


def zfill(x):
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    x = np.where(ok, x, x[ok].min() - 1)
    return (x - x.mean()) / (x.std() + 1e-9)


def load(split):
    q = Z[f"{split}_query"].copy(); q[:, 3] -= 1
    ci_ = {tuple(k): i for i, k in enumerate(q.tolist())}
    fi_ = g["_fd_index"](F[split], e_map, r_map, NR, tix)
    rows = []
    for (s, r, o, t, sel), sc in zip(C[f"{split}_cand"], C[f"{split}_cand_score"]):
        i = ci_[(s, r, o, t)]; j = fi_[(s, r, o, t)]
        assert len(j) == 1
        j = j[0]
        lists = [(np.asarray(sel), np.asarray(sc, np.float64)),
                 (Z[f"{split}_top_idx"][i], Z[f"{split}_top_score"][i].astype(np.float64)),
                 (e_map[F[split]["ix"][j]], F[split]["sc"][j].astype(np.float64))]
        ents = np.unique(np.concatenate([e for e, _ in lists]))
        ents = ents[~np.isin(ents, list(filt[(s, r, t)] - {o}))]
        if not (ents == o).any():
            rows.append(None); continue
        M = np.full((4, len(ents)), -np.inf)
        for k, (e, v) in enumerate(lists):
            m = np.isin(e, ents); M[k, np.searchsorted(ents, e[m])] = v[m]
        M[3] = (TX["H"][s] * TX["G"][r]) @ TX["H"][ents].T
        rows.append((np.vstack([zfill(M[k]) for k in range(4)]), int(np.where(ents == o)[0][0])))
    return rows


def mrr(rows, w):
    tot = 0.0
    for x in rows:
        if x is None:
            continue
        X, j = x; s = w @ X; v = s[j]
        tot += 1.0 / (1 + (s > v).sum() + ((s == v).sum() - 1) / 2)
    return tot / len(rows)


V, T = load("valid"), load("test")
names = ["ours", "CognTKE", "FreqDiff", "text"]
for k in (0, 3):
    w = np.eye(4)[k]; print(f"{names[k]} alone: valid {mrr(V, w):.4f} test {mrr(T, w):.4f}", flush=True)
for base in ((1, 0, 0), (0.7, 0.2, 0.1)):
    best = None
    for w4 in np.round(np.arange(0, 0.51, 0.05), 2):
        w = np.array([*(np.array(base) * (1 - w4)), w4]); v = mrr(V, w)
        if best is None or v > best[0]:
            best = (v, w)
    print(f"base {base} + text: best valid w_text={best[1][3]} valid {best[0]:.4f} -> TEST {mrr(T, best[1]):.4f}", flush=True)
