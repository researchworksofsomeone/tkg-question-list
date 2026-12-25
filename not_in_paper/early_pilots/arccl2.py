# Closure learner probe on real ARC-AGI-1 tasks: per-pixel quotient cells, alive iff deterministic over all demo pairs and
# covering every test key; prediction by diversity vote (Law C) among alive cells; 2 attempts.
import json, os, sys, numpy as np
from collections import Counter, defaultdict
A = sys.argv[1]
def d4(p):
    out = []
    for k in range(4):
        q = np.rot90(p, k); out += [q, q[:, ::-1]]
    return out
def pad(g, w, v=10): return np.pad(g, w, constant_values=v)
def rays(g, r, c, bg):
    H, W = g.shape; out = []
    for dr, dc in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)):
        rr, cc, col = r + dr, c + dc, 10
        while 0 <= rr < H and 0 <= cc < W:
            if g[rr, cc] != bg: col = int(g[rr, cc]); break
            rr += dr; cc += dc
        out.append(col)
    return tuple(out)
def feats(g):
    H, W = g.shape; bg = Counter(g.ravel().tolist()).most_common(1)[0][0]; P1, P2 = pad(g, 1), pad(g, 2)
    rows = [frozenset(g[r].tolist()) for r in range(H)]; cols = [frozenset(g[:, c].tolist()) for c in range(W)]
    F = defaultdict(dict)
    from scipy.ndimage import label
    comp = np.zeros((H, W), int); csize = {}; cid = 0; cinfo = {}
    for col in np.unique(g):
        lab, k = label(g == col, structure=np.ones((3, 3)))
        for j in range(1, k + 1):
            cid += 1; m = lab == j; comp[m] = cid; rr, cc = np.nonzero(m)
            sh = m[rr.min():rr.max()+1, cc.min():cc.max()+1]
            cinfo[cid] = dict(size=int(m.sum()), shape=min(q.tobytes() + bytes(q.shape) for q in d4(sh.astype(np.int8))),
                              bbox=(rr.min(), rr.max(), cc.min(), cc.max()), col=int(col))
    sizes = sorted({v["size"] for k, v in cinfo.items() if v["col"] != bg})
    for k, v in cinfo.items(): v["rank"] = ("max" if v["size"] == sizes[-1] else "min" if v["size"] == sizes[0] else "mid") if sizes and v["col"] != bg else "bg"
    for r in range(H):
        for c in range(W):
            x = int(g[r, c]); n3 = P1[r:r+3, c:c+3]; n5 = P2[r:r+5, c:c+5]; ry = rays(g, r, c, bg)
            F["own"][r, c] = (x,)
            F["n3"][r, c] = n3.tobytes()
            F["n3_d4"][r, c] = min(q.tobytes() for q in d4(n3))
            F["n3_cross"][r, c] = (x, int(P1[r, c+1]), int(P1[r+2, c+1]), int(P1[r+1, c]), int(P1[r+1, c+2]))
            F["n3_count"][r, c] = (x, tuple(sorted(Counter(n3.ravel().tolist()).items())))
            F["n5"][r, c] = n5.tobytes()
            F["rays4"][r, c] = (x,) + ry[:4]
            F["rays4_set"][r, c] = (x, frozenset(ry[:4]))
            F["rays8_set"][r, c] = (x, frozenset(ry))
            F["rowcol"][r, c] = (x, rows[r], cols[c])
            F["pos_mod2"][r, c] = (x, r % 2, c % 2)
            F["pos_mod3"][r, c] = (x, r % 3, c % 3)
            ci = cinfo[comp[r, c]]; r0, r1, c0, c1 = ci["bbox"]
            F["obj_size"][r, c] = (x, ci["size"]); F["obj_shape"][r, c] = (x, ci["shape"]); F["obj_rank"][r, c] = (x, ci["rank"])
            F["obj_edge"][r, c] = (x, r == r0, r == r1, c == c0, c == c1)
            F["inbox"][r, c] = (x, frozenset(v["col"] for v in cinfo.values() if v["col"] != bg and v["bbox"][0] <= r <= v["bbox"][1] and v["bbox"][2] <= c <= v["bbox"][3] and v["col"] != x))
            F["row"][r, c] = (x, r); F["col"][r, c] = (x, c); F["rc"][r, c] = (x, r, c)
    return F
def solve(task, quot=None):
    tr = task["train"]
    if any(np.array(p["input"]).shape != np.array(p["output"]).shape for p in tr): return None
    Fs = [feats(np.array(p["input"])) for p in tr]
    tests = [np.array(t["input"]) for t in task["test"]]; Ft = [feats(t) for t in tests]
    qs = quot or list(Fs[0].keys()); alive = []
    for q in qs:
        tab, ok, div = {}, True, defaultdict(set)
        for i, (F, p) in enumerate(zip(Fs, tr)):
            o = np.array(p["output"])
            for rc, k in F[q].items():
                y = int(o[rc])
                if tab.setdefault(k, y) != y: ok = False; break
                div[k].add(i)
            if not ok: break
        if not ok: continue
        cov = sum(k in tab for F in Ft for k in F[q].values())
        if cov: alive.append((q, tab, div))
    if not alive: return []
    if not all(any(F[q][rc] in tab for q, tab, _ in alive) for F in Ft for rc in F["own"]): return []
    preds = []
    for t, F in zip(tests, Ft):
        votes = defaultdict(Counter)
        for q, tab, div in alive:
            for rc, k in F[q].items():
                if k in tab: votes[rc][tab[k]] += len(div[k])
        g1 = np.zeros_like(t); g2 = np.zeros_like(t)
        for rc, v in votes.items():
            mc = v.most_common(2); g1[rc] = mc[0][0]; g2[rc] = mc[1][0] if len(mc) > 1 else mc[0][0]
        # second attempt: the single coarsest alive cell (fewest keys)
        full = [a for a in alive if all(k in a[1] for k in F[a[0]].values())]
        if full:
            q, tab, _ = min(full, key=lambda a: len(a[1]))
            g2 = np.array([[tab[F[q][r, c]] for c in range(t.shape[1])] for r in range(t.shape[0])])
        preds.append([g1, g2])
    return preds
def run(split, quot=None):
    d = f"{A}/data/{split}"; n = solved = same = attempted = 0
    for f in sorted(os.listdir(d)):
        task = json.load(open(f"{d}/{f}")); n += 1
        pr = solve(task, quot)
        if pr is None: continue
        same += 1
        if pr == []: continue
        attempted += 1
        ok = all(any(np.array_equal(a, np.array(t["output"])) for a in att) for att, t in zip(pr, task["test"]))
        solved += ok
    return dict(split=split, tasks=n, same_shape=same, attempted=attempted, solved=solved, quot="all" if quot is None else quot)
for split in ("training", "evaluation"):
    print(json.dumps(run(split)), flush=True)
    print(json.dumps(run(split, ["own", "n3", "n5"])), flush=True)
