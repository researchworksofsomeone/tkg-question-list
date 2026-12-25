"""Where would ICEWS14 50.9 have to come from? Per-slice MRR of ours, CognTKE, FreqDiff and their oracles on test.
Slices from the facts strictly before the query time (inverses included)."""
import pickle, numpy as np
from collections import defaultdict
b = pickle.load(open("/tmp/bk/blend14.pkl", "rb")); z = dict(np.load("/tmp/bk/cogn14_s2.npz"))
D = "work/dglcheck/prof/run1/ex_work/CognTKE/data/ICEWS14"
nr = sum(1 for _ in open(f"{D}/relation2id.txt"))
facts = []
for f in ("train", "valid", "test"):
    for line in open(f"{D}/{f}.txt"):
        s, r, o, t = map(int, line.split()[:4]); t -= 1
        facts += [(s, r, o, t), (o, r + nr, s, t)]
facts.sort(key=lambda x: x[3])
q = z["test_query"].copy(); q[:, 3] -= 1
idx = {tuple(k): i for i, k in enumerate(q.tolist())}
c = (1 / z["test_rank_ties_half"])[[idx[tuple(k)] for k in b["keys"].tolist()]]
o_, f_ = b["ours"], b["freqdiff"]
seen_tr, seen_pair, seen_s = set(), set(), set()
order = np.argsort(b["keys"][:, 3], kind="stable")
lab = np.empty(len(o_), object); fi = 0
for qi in order:
    s, r, o, t = b["keys"][qi]
    while fi < len(facts) and facts[fi][3] < t:
        S, R, O, _ = facts[fi]; seen_tr.add((S, R, O)); seen_pair.add((S, O)); seen_s.add(S); fi += 1
    lab[qi] = ("seen_triple" if (s, r, o) in seen_tr else "seen_pair_other_rel" if (s, o) in seen_pair
               else "unseen_pair" if s in seen_s else "no_history")
print(f"{'slice':22s} share   ours  CognTKE FreqDiff | oracle(o,c) oracle(o,c,f) | ours->50.9 needs (if only this slice moves)")
need = 0.509 - o_.mean()
for L in ("seen_triple", "seen_pair_other_rel", "unseen_pair", "no_history"):
    m = lab == L; sh = m.mean()
    print(f"{L:22s} {sh:.3f}  {o_[m].mean():.3f}  {c[m].mean():.3f}   {f_[m].mean():.3f}   |   {np.maximum(o_, c)[m].mean():.3f}       "
          f"{np.maximum(np.maximum(o_, c), f_)[m].mean():.3f}     |   {o_[m].mean() + need / sh:.3f}")
print(f"all                    1.000  {o_.mean():.3f}  {c.mean():.3f}   {f_.mean():.3f}   |   {np.maximum(o_, c).mean():.3f}       {np.maximum(np.maximum(o_, c), f_).mean():.3f}")
m = lab == "seen_triple"
print("seen_triple: share of questions where ours ranks the answer 1st:", np.mean(o_[m] == 1).round(3), "| RR<=1/3:", np.mean(o_[m] <= 1/3).round(3))
