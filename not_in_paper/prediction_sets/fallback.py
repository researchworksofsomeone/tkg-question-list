"""Fallback ordering for questions whose answer is outside every seed's candidate list (#117): non-candidates are
ranked after all candidates by popularity of the entity as an answer of relation r before t (ties: overall answer
count before t; then half). Writes full ranks for valid and test. Uses only facts strictly before t."""
import sys, types, pickle, numpy as np
from collections import defaultdict
ev = types.ModuleType("ev"); exec(compile(open("work/dglcheck/lh/evlib.py").read(), "evlib", "exec"), ev.__dict__)
raw = "work/dglcheck/lh/age/raw"
name, cand_files = sys.argv[1], sys.argv[2:]
d = pickle.load(open(f"work/dglcheck/conf/ens_{name}.pkl", "rb"))
D = ev.load_dataset(raw, name); NE, NR = D["NE"], D["NR"]
allf = np.vstack([ev.with_inverse(D["splits"][k], NR) for k in ("train", "valid", "test")])
allf = allf[np.argsort(allf[:, 3], kind="stable")]
truth = defaultdict(set)
for s, r, o, t in allf: truth[(int(s), int(r), int(t))].add(int(o))
need = {}
for sp in ("valid", "test"):
    q = np.asarray(d[f"{sp}_q"]); rr = np.asarray(d[f"{sp}_final"])
    for j in np.nonzero(rr == 0)[0]:
        need[(sp, int(j))] = tuple(int(x) for x in q[j])
print(name, "questions needing fallback:", len(need), flush=True)
# union of candidate sets over seeds, for those questions only
key2 = {v: k for k, v in need.items()}
union = defaultdict(set)
for f in cand_files:
    C = pickle.load(open(f, "rb"))
    for sp in ("valid", "test"):
        for (s, r, o, t, sel) in C[f"{sp}_cand"]:
            k = key2.get((int(s), int(r), int(o), int(t)))
            if k is not None: union[k].update(int(x) for x in sel)
    del C
relc = np.zeros((2 * NR, NE), np.int64); glob = np.zeros(NE, np.int64)
items = sorted(need.items(), key=lambda kv: kv[1][3])
i, out = 0, {}
for k, (s, r, o, t) in items:
    while i < len(allf) and allf[i, 3] < t:
        relc[allf[i, 1], allf[i, 2]] += 1; glob[allf[i, 2]] += 1; i += 1
    sc = relc[r] * (10 ** 7) + glob
    excl = np.zeros(NE, bool); excl[list(union[k])] = True
    excl[list(truth[(s, r, t)] - {o})] = True
    excl[o] = False
    elig = ~excl
    so = sc[o]
    out[k] = len(union[k]) + 1 + float((sc[elig] > so).sum()) + ((sc[elig] == so).sum() - 1) / 2
res = {}
for sp in ("valid", "test"):
    rr = np.asarray(d[f"{sp}_final"]); rank = np.where(rr > 0, 1.0 / np.maximum(rr, 1e-12), np.nan)
    for j in np.nonzero(rr == 0)[0]: rank[j] = out[(sp, int(j))]
    assert not np.isnan(rank).any()
    res[f"{sp}_rank_full"] = rank
np.savez(f"work/dglcheck/conf/full_{name}.npz", **res)
print(name, "median fallback rank:", np.median([v for v in out.values()]), "done", flush=True)
