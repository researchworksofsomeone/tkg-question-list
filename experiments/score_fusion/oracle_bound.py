"""Theory-first bound for ours + CognTKE on one dataset: per-question oracle and a simple 2-way switch ceiling,
from the CognTKE score dump (arrays/cogntke_<ds>_seed<s>_best.npz) and our per-question reciprocal ranks
(closure_experts/arrays/blend_<ds>.pkl). CognTKE's data files use time+1 relative to our keys (checked: constant
offset 1 on ICEWS14). Usage: python3 oracle_bound.py DUMP.npz BLEND.pkl"""
import sys, pickle, numpy as np
z = np.load(sys.argv[1]); b = pickle.load(open(sys.argv[2], "rb"))
q = z["test_query"].copy(); q[:, 3] -= 1
rr_c = 1.0 / z["test_rank_ties_half"]
idx = {tuple(k): i for i, k in enumerate(q.tolist())}
assert len(idx) == len(q), "duplicate CognTKE questions"
m = np.array([idx.get(tuple(k), -1) for k in b["keys"].tolist()])
print(f"matched {np.mean(m >= 0):.4f} of our {len(m)} test questions")
assert np.all(m >= 0)
c = rr_c[m]; o = b["ours"]; f = b["freqdiff"]
print(f"ours {o.mean():.4f}  CognTKE {c.mean():.4f}  FreqDiff {f.mean():.4f}")
print(f"oracle ours+CognTKE {np.maximum(o, c).mean():.4f}  oracle ours+FreqDiff {np.maximum(o, f).mean():.4f}  "
      f"oracle all three {np.maximum(np.maximum(o, c), f).mean():.4f}")
print(f"CognTKE strictly better on {np.mean(c > o):.3f} of questions; ours strictly better on {np.mean(o > c):.3f}")
print(f"rank correlation of RR (Spearman-ish, Pearson on RR): ours-CognTKE {np.corrcoef(o, c)[0, 1]:.3f}, ours-FreqDiff {np.corrcoef(o, f)[0, 1]:.3f}")
