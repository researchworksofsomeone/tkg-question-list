"""Common candidate pool + included/excluded-by-level analysis from saved dumps. Usage: pool2.py DATASET
Ours = 4-seed z-ensemble (closure_ensemble arrays; excluded answers have RR 0). Pool = union of the 4 seeds' candidates.
Baseline 'full' = its own time-aware filtered rank over all entities (ties half where available).
Baseline 'pool' = the baseline's scores ranked only over our pool (filtered, ties half; answer outside pool -> 0);
exact when the answer is in the baseline's dumped top-k, else bounded [1/|pool|, 1/(1+#pool members in top-k)].
Hybrid = ours on the pool, then the baseline's order over non-pool entities for excluded answers (top-k only, else 0)."""
import pickle, numpy as np, collections, sys, json, os
DS = sys.argv[1]; D = "work/dumps/"
FDDIR = {"ICEWS14": "i14", "ICEWS18": "i18", "ICEWS05-15": "i0515"}[DS]
RG = {"ICEWS14": "ICEWS14s", "ICEWS18": "ICEWS18", "ICEWS05-15": "ICEWS05-15"}[DS]
E = pickle.load(open(D + f"closure_ensemble__arrays__ensemble_{DS}.pkl", 'rb'))
Q = E['test_q'].astype(np.int64); rr = E['test_rank'].astype(float); W = E['test_witness']; n = len(Q)
pool = [None] * n
files = [D + f"closure_experts__cands__{DS}.pkl"] + [D + f"closure_ensemble__cands__{DS}_seed{s}.pkl" for s in (1, 2, 3)]
for f in files:
    C = pickle.load(open(f, 'rb'))['test_cand']
    for i, t in enumerate(C):
        assert tuple(t[:4]) == tuple(Q[i]), (f, i)
        a = np.asarray(t[4], np.int64)
        pool[i] = a if pool[i] is None else np.union1d(pool[i], a)
    del C
pool = [np.unique(p) for p in pool]
inc = np.array([np.isin(Q[i, 2], pool[i]) for i in range(n)])
assert np.all((rr > 0) == inc), "RR>0 must equal answer-in-pool"
truth = collections.defaultdict(list)
for s, r, o, t in Q: truth[(s, r, t)].append(o)
def filt(i):
    s, r, o, t = Q[i]; return np.array([x for x in truth[(s, r, t)] if x != o], np.int64)

def analyse(top_ix, top_sc, full_rr):
    """top_ix in OUR entity ids, aligned row by row with Q."""
    pr = np.zeros((n, 2)); hyb = rr.copy()
    for i in range(n):
        o = Q[i, 2]; fl = filt(i); ix = top_ix[i]; sc = top_sc[i]
        keep = ~np.isin(ix, fl) & (ix >= 0); ix, sc = ix[keep], sc[keep]
        P = np.setdiff1d(pool[i], fl)
        inP = np.isin(ix, P)
        hit = np.nonzero(ix == o)[0]
        if inc[i]:
            if len(hit):
                v = sc[hit[0]]; oth = inP & (ix != o)
                rk = 1 + np.sum(sc[oth] > v) + 0.5 * np.sum(sc[oth] == v); pr[i] = 1 / rk
            else:
                pr[i] = 1 / len(P), 1 / (1 + np.sum(inP))
        else:
            if len(hit):
                v = sc[hit[0]]; oth = (~inP) & (ix != o)
                hyb[i] = 1 / (len(P) + 1 + np.sum(sc[oth] > v) + 0.5 * np.sum(sc[oth] == v))
    names = {3: "W3", 2: "W2", 1: "W1", 0: "W0", -1: "Wn"}
    rows = []
    for lv in [3, 2, 1, 0, -1, None]:
        m = np.ones(n, bool) if lv is None else (W == lv); a = m & inc; b = m & ~inc
        f = lambda x, k: float(100 * x[k].mean()) if k.any() else float('nan')
        rows.append(dict(level="all" if lv is None else names[lv], share=float(100 * m.mean()), recall=float(100 * inc[m].mean()),
                         ours=f(rr, m), ours_included=f(rr, a), base_full=f(full_rr, m), base_included=f(full_rr, a), base_excluded=f(full_rr, b),
                         base_pool_lo=f(pr[:, 0], m), base_pool_hi=f(pr[:, 1], m), hybrid=f(hyb, m)))
    return rows

out = {}
# --- FreqDiff: rows aligned by position; entity ids mapped by name (fallback: positional pairs)
def names(p):
    d = {}
    for l in open(p):
        x = l.rstrip('\n').split('\t')
        if len(x) >= 2: d[x[0]] = int(x[1])
    return d
F = pickle.load(open(D + f"closure_experts__freqdiff__{DS}.pkl", 'rb'))['test']
assert len(F['t']) == n
a = names(f'/tmp/rg/data/{RG}/entity2id.txt'); b = names(f'/tmp/fd/data/{FDDIR}/entity2id.txt')
fd2ours = {b[k]: a[k] for k in a if k in b}
for x, y in zip(np.r_[Q[:, 0], Q[:, 2]], np.r_[F['spo'][:, 0], F['spo'][:, 2]]): fd2ours[int(y)] = int(x)
agree = np.mean([fd2ours.get(int(y)) == int(x) for x, y in zip(Q[:, 0], F['spo'][:, 0])])
assert agree == 1.0, agree
mx = max(fd2ours) + 1; lut = np.full(max(mx, int(F['ix'].max()) + 1), -1, np.int64)
for k, v in fd2ours.items(): lut[k] = v
fd_ix = lut[F['ix']]
print(DS, "FreqDiff unmapped top-k entries", float((fd_ix < 0).mean()))
out["FreqDiff"] = analyse(fd_ix, F['sc'], 1 / F['frank'].astype(float))
del F
# --- CognTKE (same ids as ours; time +1)
cgf = {"ICEWS14": "cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz", "ICEWS05-15": "cogntke_0515_seed0__arrays__cogntke_ICEWS05-15_seed0_best.npz"}.get(DS)
if cgf and os.path.exists(D + cgf):
    z = np.load(D + cgf)
    off = 0 if DS == "ICEWS05-15" else 1   # CognTKE's ICEWS14 time index is ours + 1; ICEWS05-15 matches
    kc = {(int(a_), int(b_), int(c_), int(d_) - off): i for i, (a_, b_, c_, d_) in enumerate(z['test_query'])}
    ic = np.array([kc[tuple(map(int, q))] for q in Q])
    out["CognTKE"] = analyse(z['test_top_idx'][ic].astype(np.int64), z['test_top_score'][ic], 1 / z['test_rank_ties_half'][ic].astype(float))
out["pool_size_mean"] = float(np.mean([len(p) for p in pool])); out["ours_mrr"] = float(100 * rr.mean())
json.dump(out, open(f"work/pool/{DS}.json", "w"), indent=1)
for k, v in out.items():
    if isinstance(v, list):
        print("==", k)
        for r in v: print({kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in r.items()})
print("pool size", out["pool_size_mean"], "ours", out["ours_mrr"])
