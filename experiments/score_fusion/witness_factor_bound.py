"""Witness-factorized ranking, theory-first bound on ICEWS14 (our seed-0 candidates).
Candidate witness level, from facts strictly before t (inverses included):
  3 = (s, r, c) seen; 2 = (s, c) seen with another relation; 1 = c is a neighbour of a neighbour of s; 0 = c seen
  anywhere before but farther; -1 = c never seen before (newcomer).
Bounds on test: (a) level oracle: rank the answer only among candidates of its own level;
(b) the prior-only factorization: score + log P(level) with P(level) the train-period level frequency (no query info)."""
import pickle, numpy as np
from collections import defaultdict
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


def run(split):
    Q = sorted(range(len(C[f"{split}_cand"])), key=lambda i: C[f"{split}_cand"][i][3])
    tri, nb, seen = set(), defaultdict(set), set()
    fi = 0; out = []
    for qi in Q:
        s, r, o, t, sel = C[f"{split}_cand"][qi]; sc = np.asarray(C[f"{split}_cand_score"][qi], np.float64)
        while fi < len(facts) and facts[fi][3] < t:
            S, R, O, _ = facts[fi]; tri.add((S, R, O)); nb[S].add(O); seen.add(S); seen.add(O); fi += 1
        sel = np.asarray(sel); keep = ~np.isin(sel, list(filt[(s, r, t)] - {o}))
        sel, sc = sel[keep], sc[keep]
        n1 = nb[s]; n2 = set().union(*[nb[x] for x in n1]) if n1 else set()
        lv = np.array([3 if (s, r, c) in tri else 2 if c in n1 else 1 if c in n2 else 0 if c in seen else -1 for c in sel])
        lo = 3 if (s, r, o) in tri else 2 if o in n1 else 1 if o in n2 else 0 if o in seen else -1
        out.append((sel, sc, lv, o, lo))
    return out


def rr(sel, s, o):
    j = np.where(sel == o)[0]
    if not len(j):
        return 0.0
    v = s[j[0]]
    return 1.0 / (1 + (s > v).sum() + ((s == v).sum() - 1) / 2)


T = run("test"); V = run("valid")
base = np.mean([rr(a, b, o) for a, b, _, o, _ in T])
orc = np.mean([rr(a[l == lo], b[l == lo], o) for a, b, l, o, lo in T])
lvls = np.array([lo for *_, lo in T]); print("test answer-level shares:", {k: round(float(np.mean(lvls == k)), 3) for k in (3, 2, 1, 0, -1)})
print(f"test MRR ours {base:.4f} | level-oracle (rank only within the answer's level) {orc:.4f}  (+{orc - base:.4f})")
pv = np.array([lo for *_, lo in V]); prior = {k: max(np.mean(pv == k), 1e-4) for k in (3, 2, 1, 0, -1)}
for lam in (0.5, 1, 2):
    m = np.mean([rr(a, b + lam * np.log([prior[x] for x in l]), o) for a, b, l, o, _ in T])
    print(f"prior-only factorization lam={lam}: test {m:.4f}")
pickle.dump(dict(T=[(lo, l) for a, b, l, o, lo in T], V=[(lo, l) for a, b, l, o, lo in V]), open("/tmp/bk/levels14.pkl", "wb"))
