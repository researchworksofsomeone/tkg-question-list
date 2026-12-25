"""Witness-conditioned conformal prediction sets (#115). Calibrate on valid, evaluate on test.
Rank R = 1/RR from our final per-question scores (ties half; RR = 0 -> not a candidate -> R = inf)."""
import os, sys, types, pickle, json, numpy as np
from collections import defaultdict
ev = types.ModuleType("ev"); exec(compile(open("work/dglcheck/lh/evlib.py").read(), "evlib", "exec"), ev.__dict__)
raw = "work/dglcheck/lh/age/raw"

def witness(D, Q):
    """Level (3,2,1,0,-1) and W3 age for questions Q (s,r,o,t) from all facts strictly before t."""
    NR = D["NR"]
    allf = np.vstack([ev.with_inverse(D["splits"][k], NR) for k in ("train", "valid", "test")])
    allf = allf[np.argsort(allf[:, 3], kind="stable")]
    order = np.argsort(Q[:, 3], kind="stable")
    last, nb, seen = {}, defaultdict(set), set()
    i, lev, age = 0, np.zeros(len(Q), int), np.full(len(Q), -1)
    for j in order:
        s, r, o, t = map(int, Q[j])
        while i < len(allf) and allf[i, 3] < t:
            S, R, O, T = map(int, allf[i]); last[(S, R, O)] = T; nb[S].add(O); seen.update((S, O)); i += 1
        if (s, r, o) in last: lev[j], age[j] = 3, t - last[(s, r, o)]
        elif o in nb[s]: lev[j] = 2
        elif any(o in nb[x] for x in nb[s]): lev[j] = 1
        else: lev[j] = 0 if o in seen else -1
    return lev, age

def cells(lev, age, edges):
    c = np.where(lev == 3, 100 + np.digitize(age, edges), lev)
    return c

def qhat(r, alpha):
    n = len(r); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(r)[k - 1]

def evaluate(name, alpha, rv, rt, cv, ct, NE, label):
    out = {}
    groups = np.unique(np.concatenate([cv, ct]))
    q = {g: qhat(rv[cv == g], alpha) if (cv == g).sum() >= 20 else np.inf for g in groups}
    Q = np.array([q[g] for g in ct])
    size = np.minimum(Q, NE)
    cov = rt <= Q
    out = dict(method=label, coverage=float(cov.mean()), mean_size=float(size.mean()), median_size=float(np.median(size)),
               share_size_le10=float((size <= 10).mean()))
    return out, cov, size

if __name__ == "__main__":
    res = {}
    for name in sys.argv[1:]:
        d = pickle.load(open(f"work/dglcheck/conf/ens_{name}.pkl", "rb"))
        D = ev.load_dataset(raw, name); NE = D["NE"]
        lv, av = witness(D, d["valid_q"]); lt, at = witness(D, d["test_q"])
        assert (lt == np.asarray(d["test_witness"]) ).mean() > 0.97, "witness mismatch with the notebook's levels"
        rr_v, rr_t = d["valid_final"], d["test_final"]
        rv = np.where(rr_v > 0, 1.0 / np.maximum(rr_v, 1e-12), np.inf); rt = np.where(rr_t > 0, 1.0 / np.maximum(rr_t, 1e-12), np.inf)
        import os
        if os.environ.get("FULL") and os.path.exists(f"work/dglcheck/conf/full_{name}.npz"):
            F = np.load(f"work/dglcheck/conf/full_{name}.npz"); rv, rt = F["valid_rank_full"], F["test_rank_full"]
            print(name, "using fallback full ranks")
        edges = [2, 4, 8, 16, 32, 64, 128]
        res[name] = {}
        for alpha in (0.1, 0.2):
            rows = []
            relv, relt = np.asarray(d["valid_q"])[:, 1], np.asarray(d["test_q"])[:, 1]
            for label, cv, ct in (("marginal", np.zeros(len(lv), int), np.zeros(len(lt), int)),
                                  ("by relation [prior art]", relv, relt),
                                  ("by level", lv, lt),
                                  ("by level + W3 age", cells(lv, av, edges), cells(lt, at, edges))):
                o, cov, size = evaluate(name, alpha, rv, rt, cv, ct, NE, label)
                o["per_level"] = {int(k): dict(n=int((lt == k).sum()), coverage=round(float(cov[lt == k].mean()), 3),
                                              mean_size=round(float(size[lt == k].mean()), 1), median_size=float(np.median(size[lt == k])))
                                  for k in (3, 2, 1, 0, -1) if (lt == k).any()}
                rows.append(o)
                print(f"{name:10s} a={alpha} {label:18s} cov {o['coverage']:.3f} | mean size {o['mean_size']:7.1f} median {o['median_size']:6.1f} "
                      f"<=10: {o['share_size_le10']:.2f} | per level (cov, median size): "
                      + " ".join(f"W{k if k >= 0 else 'n'} {v['coverage']:.2f}/{v['median_size']:.0f}" for k, v in o["per_level"].items()), flush=True)
            res[name][str(alpha)] = rows
    json.dump(res, open("work/dglcheck/conf/wsets_" + ("full_" if os.environ.get("FULL") else "") + "_".join(sys.argv[1:]) + ".json", "w"), indent=1)
