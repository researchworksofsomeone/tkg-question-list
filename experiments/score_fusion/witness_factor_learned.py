"""Witness-factorized re-ranking with a LEARNED query-level predictor of the answer's witness level (ICEWS14).
score'(c) = z(score_ours(c)) + lam * log P(level(c) | q). P is a gradient-boosted classifier on query features only
(no candidate label): counts of candidates per level, our score statistics per level, past repeat rates of s, (s,r)
and r, history sizes. Trained on VALID with 5-fold cross-fitting (out-of-fold P on valid picks lam); refit on all of
valid for TEST, which is scored once. Levels: 3 seen triple, 2 seen pair, 1 two hops, 0 farther, -1 newcomer."""
import pickle, numpy as np
from collections import defaultdict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold
C = pickle.load(open("/tmp/bk/cands14.pkl", "rb"))
D = "work/dglcheck/prof/run1/ex_work/CognTKE/data/ICEWS14"
nr = sum(1 for _ in open(f"{D}/relation2id.txt"))
facts = []
for f in ("train", "valid", "test"):
    for line in open(f"{D}/{f}.txt"):
        s, r, o, t = map(int, line.split()[:4]); t -= 1
        facts += [(s, r, o, t), (o, r + nr, s, t)]
facts.sort(key=lambda x: x[3])
filt = defaultdict(set)
for s, r, o, t in facts:
    filt[(s, r, t)].add(o)
LV = (3, 2, 1, 0, -1)


def run(split):
    Q = sorted(range(len(C[f"{split}_cand"])), key=lambda i: C[f"{split}_cand"][i][3])
    tri, nb, seen = set(), defaultdict(set), set()
    rep_s, tot_s, rep_sr, tot_sr, rep_r, tot_r = (defaultdict(int) for _ in range(6))
    fi = 0; out = []
    for qi in Q:
        s, r, o, t, sel = C[f"{split}_cand"][qi]; sc = np.asarray(C[f"{split}_cand_score"][qi], np.float64)
        while fi < len(facts) and facts[fi][3] < t:
            S, R, O, _ = facts[fi]
            rep = (S, R, O) in tri
            rep_s[S] += rep; tot_s[S] += 1; rep_sr[(S, R)] += rep; tot_sr[(S, R)] += 1; rep_r[R] += rep; tot_r[R] += 1
            tri.add((S, R, O)); nb[S].add(O); seen.add(S); seen.add(O); fi += 1
        sel = np.asarray(sel); keep = ~np.isin(sel, list(filt[(s, r, t)] - {o}))
        sel, sc = sel[keep], sc[keep]
        n1 = nb[s]; n2 = set().union(*[nb[x] for x in n1]) if n1 else set()
        lv = np.array([3 if (s, r, c) in tri else 2 if c in n1 else 1 if c in n2 else 0 if c in seen else -1 for c in sel])
        lo = 3 if (s, r, o) in tri else 2 if o in n1 else 1 if o in n2 else 0 if o in seen else -1
        z = (sc - sc.mean()) / (sc.std() + 1e-9) if len(sc) > 1 else sc * 0
        f = [len(sel), tot_s[s], rep_s[s] / max(tot_s[s], 1), tot_sr[(s, r)], rep_sr[(s, r)] / max(tot_sr[(s, r)], 1),
             rep_r[r] / max(tot_r[r], 1), r, len(n1), z.max() if len(z) else 0]
        for k in LV:
            m = lv == k
            f += [m.sum(), z[m].max() if m.any() else -5, (np.sort(z[m])[-2] if m.sum() > 1 else -5)]
        f.append(lv[np.argmax(z)] if len(z) else -2)
        out.append((sel, z, lv, o, lo, np.array(f, np.float64)))
    return out


def rr(sel, s, o):
    j = np.where(sel == o)[0]
    if not len(j):
        return 0.0
    v = s[j[0]]
    return 1.0 / (1 + (s > v).sum() + ((s == v).sum() - 1) / 2)


def mrr(rows, P, lam):
    tot = 0.0
    for (sel, z, lv, o, lo, f), p in zip(rows, P):
        lp = np.log(np.clip(p, 1e-4, 1))[np.searchsorted(-np.array(LV), -lv)] if lam else 0
        tot += rr(sel, z + lam * lp, o)
    return tot / len(rows)


V, T = run("valid"), run("test")
Xv = np.array([x[5] for x in V]); yv = np.array([x[4] for x in V]); Xt = np.array([x[5] for x in T])
mk = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
classes = np.array(sorted(LV, reverse=True))   # 3, 2, 1, 0, -1 (same order as LV)
def proba(model, X):
    p = np.zeros((len(X), 5)); pp = model.predict_proba(X)
    for j, c in enumerate(model.classes_):
        p[:, list(classes).index(c)] = pp[:, j]
    return p
Pv = np.zeros((len(V), 5))
for tr, te in KFold(5, shuffle=True, random_state=0).split(Xv):
    Pv[te] = proba(mk().fit(Xv[tr], yv[tr]), Xv[te])
Pt = proba(mk().fit(Xv, yv), Xt)
acc = np.mean(classes[Pv.argmax(1)] == yv)
print(f"level predictor (out-of-fold on valid): accuracy {acc:.3f} vs majority {np.mean(yv == 3):.3f}")
grid = [0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
vs = {lam: mrr(V, Pv, lam) for lam in grid}
for lam in grid:
    print(f"lam {lam}: valid(oof) {vs[lam]:.4f}")
lb = max(vs, key=vs.get)
print(f"best lam {lb}: TEST {mrr(T, Pt, lb):.4f} vs ours {mrr(T, Pt, 0):.4f}")
