# Scalable learned closure ranker: one chronological pass; abstract (name-quotient) cells kept as incremental counters;
# expensive features computed on the candidate set only. Usage: ranker2.py DATA_DIR LAM NTRAIN [DROP]
import sys, re, os, json, time, numpy as np, lightgbm as lgb
from collections import defaultdict, Counter
NTRAIN = int(sys.argv[3]); EMB = os.environ.get("EMB"); DROP = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "").split(",") if x]
sys.argv = sys.argv[:3]
exec(open("probe.py").read().split("def mrr")[0])
W = 7; NCAND = 300
tsort = np.argsort(allf[:, 3], kind="stable"); C = allf[tsort]; tst = np.searchsorted(C[:, 3], np.arange(len(ts) + 1))
def window(t): return C[tst[max(0, t - W)]:tst[t]]
inv = {v: k for k, v in E.items()}
def parse(n):
    m = re.match(r"^(.*)_\((.*)\)$", n); return (m.group(2), m.group(1)) if m else (n, "<country>")
P = [parse(inv[i]) for i in range(NE)]
cmap, rmap = {}, {}
cty = np.array([cmap.setdefault(p[0], len(cmap)) for p in P]); role = np.array([rmap.setdefault(p[1], len(rmap)) for p in P])
Z = np.load(EMB) if EMB else None
cellC = defaultdict(Counter); cellR = defaultdict(Counter)   # (rh, cty_s) -> Counter[(cty_o, role_o)], (rh, role_s) -> Counter[role_o]
def feats(s, rh, t):
    h = hist(s, t); f = np.zeros((NE, 16))
    if len(h):
        dt = t - h[:, 3]; f[:, 0] = scores(s, rh, t, False); same = h[:, 1] == rh
        np.add.at(f[:, 1], h[same, 2], 1.0); np.add.at(f[:, 2], h[:, 2], 1.0)
        last = np.full(NE, 400.0); np.minimum.at(last, h[same, 2], dt[same]); f[:, 3] = np.log1p(last)
        lasta = np.full(NE, 400.0); np.minimum.at(lasta, h[:, 2], dt); f[:, 4] = np.log1p(lasta)
        for x in np.unique(h[-30:, 2]):
            g = hist(x, t)[-30:]; np.add.at(f[:, 5], g[:, 2], 1.0)
        f[:, 13] = len(h)
    w = window(t); f[:, 6] = np.bincount(w[w[:, 1] == rh][:, 2], minlength=NE); f[:, 7] = np.bincount(w[:, 2], minlength=NE)
    if EMB is not None:
        a, b, c, d = Z["Er"][s], Z["Ei"][s], Z["Rr"][rh], Z["Ri"][rh]
        e = (a * c - b * d) @ Z["Er"].T + (a * d + b * c) @ Z["Ei"].T
        f[:, 14] = e; f[:, 15] = (e >= np.sort(e)[-50]).astype(float)
    gen = [k for k in (0, 5, 6, 14) if k not in DROP and (k != 14 or EMB is not None)]
    sel = np.unique(np.concatenate([np.argsort(-f[:, k])[:NCAND // 3] for k in gen] + [np.nonzero(f[:, 2])[0]]))
    if 8 not in DROP:   # abstract cells, plus the classes they rank highest added as candidates
        cc = cellC.get((rh, cty[s]))
        if cc:
            top = {k for k, _ in cc.most_common(5)}
            extra = np.nonzero(np.isin(cty * 100000 + role, [a * 100000 + b for a, b in top]))[0][:NCAND // 3]
            sel = np.unique(np.concatenate([sel, extra]))
    F = f[sel]
    if 8 not in DROP:
        cc = cellC.get((rh, cty[s]), {}); cr = cellR.get((rh, role[s]), {})
        F[:, 8] = [cc.get((cty[e], role[e]), 0) for e in sel]; F[:, 9] = [cr.get(role[e], 0) for e in sel]
        F[:, 10] = cty[sel] == cty[s]; F[:, 11] = role[sel] == role[s]
    F[:, 12] = sel == s; F[:, DROP] = 0
    return sel, F
qtr = tr[tr[:, 3] >= (int(np.quantile(tr[:, 3], 0.75)) if EMB else 31)]; qtr = qtr[rng.choice(len(qtr), min(NTRAIN, len(qtr)), replace=False)]
Q = {"train": qtr, "valid": va, "test": te}; byt = defaultdict(list)
for k, q in Q.items():
    for row in q: byt[int(row[3])].append((k, row))
facts_at = defaultdict(list)
for s, r, o, t in allf: facts_at[int(t)].append((s, r, o))
out = {"valid": [], "test": []}; trainX, trainy, traing = [], [], []; m = None; t0 = time.time()
tfirst = int(min(va[:, 3].min(), te[:, 3].min()))
def rr_of(sc, yy):
    so = sc[yy == 1][0]; return 1 / (1 + (sc > so).sum() + ((sc == so).sum() - 1) / 2)
for t in range(len(ts)):
    if t == tfirst and m is None:
        X = np.vstack(trainX); y = np.concatenate(trainy)
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=50, verbose=-1).fit(X, y, group=traing)
        del X, y, trainX[:], trainy[:]; print("fit at t=%d, %.0fs" % (t, time.time() - t0), flush=True)
    for k, (s, rh, o, _) in byt.get(t, []):
        sel, F = feats(s, rh, t); filt = set(truth[(s, rh, t)]) - {o}; keep = np.array([c not in filt for c in sel])
        F = F[keep].astype(np.float32); yy = (sel[keep] == o).astype(int); h = hist(s, t); sn = len(h) > 0 and (h[:, 2] == o).any(); st = len(h) > 0 and ((h[:, 2] == o) & (h[:, 1] == rh)).any()
        if k == "train":
            if t < tfirst: trainX.append(F); trainy.append(yy); traing.append(len(yy))
        else:
            out[k].append((rr_of(m.predict(F), yy) if yy.any() else 0.0, bool(yy.any()), sn, st))
    for s, r, o in facts_at[t]:
        cellC[(r, cty[s])][(cty[o], role[o])] += 1; cellR[(r, role[s])][role[o]] += 1
    if t % 50 == 0: print("t=%d %.0fs" % (t, time.time() - t0), flush=True)
print("pass %.0fs" % (time.time() - t0), flush=True)
for k in ("valid", "test"):
    rr = np.array([a[0] for a in out[k]]); seen = np.array([a[2] for a in out[k]])
    print(json.dumps(dict(data=os.path.basename(D), split=k, drop=DROP, MRR=round(float(rr.mean()), 4), H1=round(float((rr >= 1).mean()), 4), H3=round(float((rr >= 1/3.5).mean()), 4),
          H10=round(float((rr >= 1 / 10.5).mean()), 4), MRR_seen=round(float(rr[seen].mean()), 4), MRR_unseen=round(float(rr[~seen].mean()), 4), unseen_share=round(float(1 - seen.mean()), 3), MRR_unseen_triple=round(float(np.mean([a[0] for a in out[k] if not a[3]])), 4), unseen_triple_share=round(float(np.mean([not a[3] for a in out[k]])), 3),
          recall=round(float(np.mean([a[1] for a in out[k]])), 4))), flush=True)
