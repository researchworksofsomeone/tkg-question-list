"""Score-level fusion of ours (closure learner, seed 0 candidates) and CognTKE (top-100 dump), weights fitted on
VALID only, evaluated once on TEST. Time-aware filtered MRR with ties counted half, over the union of candidates
(entities in neither list score -inf for both; if the answer is in neither list its RR is 0 for every method,
matching our candidate-set evaluation). Usage: python3 fuse.py DUMP.npz CANDS.pkl DATADIR"""
import sys, pickle, numpy as np
from collections import defaultdict
z = dict(np.load(sys.argv[1])); C = pickle.load(open(sys.argv[2], "rb")); D = sys.argv[3]   # dict: npz members decompress on every access otherwise
nr = sum(1 for _ in open(f"{D}/relation2id.txt"))
filt = defaultdict(set)
for f in ("train", "valid", "test"):
    for line in open(f"{D}/{f}.txt"):
        s, r, o, t = map(int, line.split()[:4]); t -= 1          # CognTKE files: time+1 vs our keys
        filt[(s, r, t)].add(o); filt[(o, r + nr, t)].add(s)


def load(split):
    q = z[f"{split}_query"].copy(); q[:, 3] -= 1
    idx = {tuple(k): i for i, k in enumerate(q.tolist())}
    rows = []
    for (s, r, o, t, sel), sc in zip(C[f"{split}_cand"], C[f"{split}_cand_score"]):
        i = idx[(s, r, o, t)]
        ci, cs = z[f"{split}_top_idx"][i], z[f"{split}_top_score"][i].astype(np.float64)
        ents = np.union1d(sel, ci)
        a = np.full(len(ents), -np.inf); b = np.full(len(ents), -np.inf)
        a[np.searchsorted(ents, sel)] = np.asarray(sc, np.float64)
        b[np.searchsorted(ents, ci)] = cs
        keep = ~np.isin(ents, list(filt[(s, r, t)] - {o}))
        rows.append((ents[keep], a[keep], b[keep], o))
    return rows


def feats(a, b, kind):
    if kind == "rank":   # reciprocal-rank fusion, k=60 style with ranks within each list
        ra = np.argsort(np.argsort(-a)) + 1.0; rb = np.argsort(np.argsort(-b)) + 1.0
        fa = np.where(np.isfinite(a), 1 / (60 + ra), 0); fb = np.where(np.isfinite(b), 1 / (60 + rb), 0)
        return fa, fb
    fa = np.where(np.isfinite(a), a, np.nanmin(np.where(np.isfinite(a), a, np.nan)) - 1 if np.isfinite(a).any() else 0)
    fb = np.where(np.isfinite(b), b, np.nanmin(np.where(np.isfinite(b), b, np.nan)) - 1 if np.isfinite(b).any() else 0)
    if kind == "z":
        fa = (fa - fa.mean()) / (fa.std() + 1e-9); fb = (fb - fb.mean()) / (fb.std() + 1e-9)
    return fa, fb


_CACHE = {}


def mrr(rows, w, kind):
    key = (id(rows), kind)
    if key not in _CACHE:   # features computed once per (split, kind); only the weight changes below
        _CACHE[key] = [(feats(a, b_, kind), int(np.where(ents == o)[0][0])) for ents, a, b_, o in rows if (ents == o).any()]
    tot = 0.0
    for (fa, fb), j in _CACHE[key]:
        s = (1 - w) * fa + w * fb
        v = s[j]
        tot += 1.0 / (1 + (s > v).sum() + ((s == v).sum() - 1) / 2)
    return tot / len(rows)


V, T = load("valid"), load("test")
print("ours alone (w=0) valid/test:", round(mrr(V, 0, "z"), 4), round(mrr(T, 0, "z"), 4),
      "| CognTKE alone (w=1):", round(mrr(V, 1, "z"), 4), round(mrr(T, 1, "z"), 4))
for kind in ("z", "rank"):
    grid = np.round(np.arange(0, 1.01, 0.1), 2)
    vs = [mrr(V, w, kind) for w in grid]
    wb = grid[int(np.argmax(vs))]
    print(f"{kind}: best valid w={wb} valid {max(vs):.4f} -> TEST {mrr(T, wb, kind):.4f}")
