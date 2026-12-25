# Adds length-2 temporal rule cells r1(s,x,t1), r2(x,o,t2) -> rh(s,o,t), t1,t2 < t, to the length-1 model.
import sys, json, numpy as np, time
from collections import defaultdict
exec(open("probe.py").read().split("def mrr")[0])
M = 40  # most recent history entries used per hop
def hops(s, t):
    h = hist(s, t)[-M:]; out = []
    for r1, x, t1 in zip(h[:, 1], h[:, 2], h[:, 3]):
        g = hist(x, t)[-M:]
        g = g[g[:, 2] != s]
        if len(g): out.append(np.c_[np.full(len(g), r1), g[:, 1], g[:, 2], np.maximum(t1, g[:, 3])])
    return np.vstack(out) if out else np.zeros((0, 4), np.int64)
hit2 = defaultdict(float); att2 = defaultdict(float); t0 = time.time()
for s, rh, o, t in tr[rng.choice(len(tr), 15000, replace=False)]:
    P = hops(s, t)
    if not len(P): continue
    key = np.unique((P[:, 0] * NR2 + P[:, 1]) * NE + P[:, 2]); rr, ob = key // NE, key % NE
    good = np.isin(ob, list(truth[(s, rh, t)]))
    for k, g in zip(*np.unique(rr, return_counts=True)): att2[(int(k), rh)] += g
    for k, g in zip(*np.unique(rr[good], return_counts=True)): hit2[(int(k), rh)] += g
print("len2 conf learned in %.0fs, %d rules" % (time.time() - t0, len(hit2)), flush=True)
def scores2(s, rh, t):
    sc1 = scores(s, rh, t, False); P = hops(s, t); sc1 = sc1 if sc1 is not None else np.zeros(NE)
    lg = np.zeros(NE)
    if len(P):
        c = np.array([hit2.get((int(a * NR2 + b), rh), 0) / (att2.get((int(a * NR2 + b), rh), 0) + 5.0) for a, b in zip(P[:, 0], P[:, 1])])
        w = np.clip(c * np.exp(-LAM * (t - P[:, 3])), 0, 0.999)
        lg = lg + np.bincount(P[:, 2], weights=np.log1p(-w), minlength=NE)
    return sc1 + ALPHA * (1 - np.exp(lg))
def mrr2(Q):
    rr = []; seen = []
    for s, rh, o, t in Q:
        h = hist(s, t); sc = scores2(s, rh, t).copy()
        filt = [x for x in truth[(s, rh, t)] if x != o]; sc[filt] = -1
        rr.append(1 / (1 + (sc > sc[o]).sum() + ((sc == sc[o]).sum() - 1) / 2)); seen.append(len(h) > 0 and (h[:, 2] == o).any())
    rr, seen = np.array(rr), np.array(seen)
    return dict(MRR=float(rr.mean()), H1=float((rr >= 1).mean()), H10=float((rr >= 1 / 10.5).mean()), MRR_unseen_pair=float(rr[~seen].mean()))
for ALPHA in (0.3, 0.05, 0.005):
  t0 = time.time(); print(json.dumps(dict(alpha=ALPHA, split="test", method="rules_len1+2", lam=LAM, **mrr2(te), sec=round(time.time() - t0))), flush=True)
