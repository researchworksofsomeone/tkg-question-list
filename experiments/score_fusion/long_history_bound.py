"""Long-history bound for ICEWS14: add real ICEWS facts from 2005-2013 (ICEWS05-15 days < 3287, i.e. strictly before
2014-01-01; offset verified: ICEWS14 day t == ICEWS05-15 day t+3286 for 100% of 20k mappable facts) to H_t, mapped by
normalised entity/relation names. Recompute each test question's witness level and project MRR with Identity 1 using
our per-level scores (ensemble). No 2014+ fact from ICEWS05-15 is used."""
import collections, numpy as np
D = "work/dglcheck/prof/run1/ex_work/CognTKE/data"
def names(p):
    d = {}
    for l in open(p, encoding="utf-8"):
        a = l.rstrip("\r\n").split("\t"); d[int(a[1])] = a[0].replace("_", " ").strip('"')
    return d
e14, e05 = names(f"{D}/ICEWS14/entity2id.txt"), names(f"{D}/ICEWS05-15/entity2id.txt")
r14, r05 = names(f"{D}/ICEWS14/relation2id.txt"), names(f"{D}/ICEWS05-15/relation2id.txt")
m_e = {k05: k14 for k14, v in e14.items() for k05 in [ {v2: k for k, v2 in e05.items()}.get(v)] if k05 is not None}
ir14 = {v: k for k, v in r14.items()}; m_r = {k: ir14[v] for k, v in r05.items() if v in ir14}
NR = len(r14)
old = []
for f in ("train", "valid", "test"):
    for l in open(f"{D}/ICEWS05-15/{f}.txt"):
        s, r, o, t = map(int, l.split()[:4])
        if t < 3287 and s in m_e and o in m_e and r in m_r:
            old.append((m_e[s], m_r[r], m_e[o], t - 3287))           # negative times = before 2014
print("pre-2014 facts mappable to ICEWS14 ids:", len(old))
cur = []
for f in ("train", "valid", "test"):
    for l in open(f"{D}/ICEWS14/{f}.txt"):
        s, r, o, t = map(int, l.split()[:4]); cur.append((s, r, o, t - 1))
def levels(facts, qs):
    ev = sorted([(t, s, r, o) for s, r, o, t in facts] + [(t, o, r + NR, s) for s, r, o, t in facts])
    tri, nb, seen = set(), collections.defaultdict(set), set(); i = 0; out = []
    for s, r, o, t in sorted(qs, key=lambda x: x[3]):
        while i < len(ev) and ev[i][0] < t:
            _, S, R, O = ev[i]; tri.add((S, R, O)); nb[S].add(O); seen.add(S); seen.add(O); i += 1
        if (s, r, o) in tri: out.append(3)
        elif o in nb[s]: out.append(2)
        elif any(o in nb[x] for x in nb[s]): out.append(1)
        elif o in seen: out.append(0)
        else: out.append(-1)
    return np.array(out)
qs = []
for l in open(f"{D}/ICEWS14/test.txt"):
    s, r, o, t = map(int, l.split()[:4]); qs += [(s, r, o, t - 1), (o, r + NR, s, t - 1)]
L0, L1 = levels(cur, qs), levels(cur + old, qs)
m = {3: 72.95, 2: 35.65, 1: 8.71, 0: 6.57, -1: 2.64}   # ours, ensemble, per level (closure_ensemble REPORT)
for name, L in (("benchmark history (2014 only)", L0), ("+ real 2005-2013 history", L1)):
    sh = {k: np.mean(L == k) for k in (3, 2, 1, 0, -1)}
    print(f"{name:32s} shares W3 {sh[3]:.3f} W2 {sh[2]:.3f} W1 {sh[1]:.3f} W0 {sh[0]:.3f} Wn {sh[-1]:.3f} | Identity-1 projection {sum(sh[k] * m[k] for k in sh):.2f}")
print("transition matrix (rows: 2014-only level, cols: with long history):")
for a in (3, 2, 1, 0, -1):
    print(a, [int(np.sum((L0 == a) & (L1 == b))) for b in (3, 2, 1, 0, -1)])
