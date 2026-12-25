# Verifier-power probe: for each same-shape task, alive cells give constraints on the test pixels they cover.
# Measure task-level partial coverage, pixel coverage, and whether every constraint agrees with the true output.
import json, os, sys, numpy as np
from collections import defaultdict, Counter
sys.argv = [sys.argv[0], sys.argv[1]]; exec(open("arccl2.py").read().split("def solve")[0])
def constraints(task):
    tr = task["train"]
    if any(np.array(p["input"]).shape != np.array(p["output"]).shape for p in tr): return None
    Fs = [feats(np.array(p["input"])) for p in tr]; Ft = [feats(np.array(t["input"])) for t in task["test"]]
    out = []
    for F in Ft:
        cons = defaultdict(set)
        for q in Fs[0]:
            tab, ok = {}, True
            for Fi, p in zip(Fs, tr):
                o = np.array(p["output"])
                for rc, k in Fi[q].items():
                    if tab.setdefault(k, int(o[rc])) != int(o[rc]): ok = False; break
                if not ok: break
            if not ok or len(tab) <= 1 and q != "own": pass
            if ok:
                for rc, k in F[q].items():
                    if k in tab: cons[rc].add(tab[k])
        out.append(cons)
    return out
for split in ("training", "evaluation"):
    d = f"{A}/data/{split}"; R = Counter(); pix = []; 
    for f in sorted(os.listdir(d)):
        task = json.load(open(f"{d}/{f}")); C = constraints(task)
        if C is None: R["other_shape"] += 1; continue
        for cons, t in zip(C, task["test"]):
            o = np.array(t["output"]); n = o.size
            cov = [rc for rc in cons]; amb = sum(len(cons[rc]) > 1 for rc in cov)
            wrong = sum(int(o[rc]) not in cons[rc] for rc in cov)
            R["tests"] += 1; R["tests_with_any_cover"] += bool(cov); R["tests_all_constraints_true"] += (wrong == 0)
            pix.append((len(cov) / n, amb / max(len(cov), 1), wrong / max(len(cov), 1)))
    pix = np.array(pix)
    print(split, dict(R), "mean pixel cover %.3f, ambiguous %.3f, wrong-constraint pixel rate %.4f" % tuple(pix.mean(0)))
    print("  frac tests with cover >=0.5: %.3f, >=0.9: %.3f" % ((pix[:, 0] >= .5).mean(), (pix[:, 0] >= .9).mean()))
