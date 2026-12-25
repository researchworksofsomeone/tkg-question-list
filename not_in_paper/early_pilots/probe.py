# Temporal KG forecasting probe (ICEWS, extrapolation, time-aware filtered MRR). Length-1 temporal rule cells
# rb(s,o,t') -> rh(s,o,t), noisy-or with recency decay; recurrency-only ablation (rb == rh).
import sys, json, numpy as np, time
from collections import defaultdict
D = sys.argv[1]; LAM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
def read(f):
    return [l.rstrip("\n").split("\t") for l in open(f"{D}/{f}") if l.strip()]
raw = {k: read(f"{k}.txt") for k in ("train", "valid", "test")}
E, R, T = {}, {}, {}
for k in raw:
    for s, r, o, t in raw[k]:
        E.setdefault(s, len(E)); E.setdefault(o, len(E)); R.setdefault(r, len(R)); T.setdefault(t, None)
ts = {t: i for i, t in enumerate(sorted(T))}; NR = len(R); NE = len(E)
def enc(rows):  # with inverse relations
    a = np.array([[E[s], R[r], E[o], ts[t]] for s, r, o, t in rows], np.int64)
    inv = a[:, [2, 1, 0, 3]].copy(); inv[:, 1] += NR
    return np.vstack([a, inv])
tr, va, te = enc(raw["train"]), enc(raw["valid"]), enc(raw["test"])
allf = np.vstack([tr, va, te]); NR2 = 2 * NR
# subject histories (all facts; we always mask t' < t)
order = np.lexsort((allf[:, 3], allf[:, 0])); A = allf[order]
starts = np.searchsorted(A[:, 0], np.arange(NE + 1))
truth = defaultdict(set)
for s, r, o, t in allf: truth[(s, r, t)].add(o)
def hist(s, t):
    h = A[starts[s]:starts[s + 1]]; return h[h[:, 3] < t]
# rule confidence from training queries
rng = np.random.default_rng(0); idx = rng.choice(len(tr), min(60000, len(tr)), replace=False)
hits = np.zeros((NR2, NR2)); att = np.zeros((NR2, NR2)); t0 = time.time()
for s, rh, o, t in tr[idx]:
    h = hist(s, t)
    if len(h) == 0: continue
    key = np.unique(h[:, 1] * NE + h[:, 2]); rb, ob = key // NE, key % NE
    np.add.at(att, (rb, rh), 1); good = np.isin(ob, list(truth[(s, rh, t)]))
    np.add.at(hits, (rb[good], rh), 1)
conf = (hits) / (att + 5.0)
print("conf learned in %.0fs" % (time.time() - t0), flush=True)
def scores(s, rh, t, recur_only):
    h = hist(s, t)
    if len(h) == 0: return None
    c = conf[h[:, 1], rh] if not recur_only else np.where(h[:, 1] == rh, conf[rh, rh] + 1e-6, 0.0)
    w = np.clip(c * np.exp(-LAM * (t - h[:, 3])), 0, 0.999)
    lg = np.bincount(h[:, 2], weights=np.log1p(-w), minlength=NE)
    return 1 - np.exp(lg)
def mrr(Q, recur_only):
    rr = []
    for s, rh, o, t in Q:
        sc = scores(s, rh, t, recur_only)
        if sc is None: rr.append(1 / (NE / 2)); continue
        filt = [x for x in truth[(s, rh, t)] if x != o]; sc = sc.copy(); sc[filt] = -1
        better = (sc > sc[o]).sum(); ties = (sc == sc[o]).sum() - 1
        rr.append(1 / (1 + better + ties / 2))
    rr = np.array(rr); return dict(MRR=float(rr.mean()), H1=float((rr >= 1).mean()), H10=float((rr >= 1 / 10.5).mean()))
for name, Q in (("valid", va), ("test", te)):
    for ro in (True, False):
        t0 = time.time(); r = mrr(Q, ro)
        print(json.dumps(dict(split=name, method="recurrency" if ro else "rules_len1", lam=LAM, **r, sec=round(time.time() - t0))), flush=True)
