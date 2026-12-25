"""Implementable witness-conditioned prediction sets (correction of #115-#119).
The earlier evaluation used q_hat of the TRUE answer's level as the set size, which is not a set one can build at
test time (the answer's level is unknown). A valid label-conditional (Mondrian-by-label) set is built per candidate:
  global-rank version : C(q) = {c : R(c) <= qhat_{l(c)}},   R = rank among all entities (filtered)
  within-level version: C(q) = U_g {top-qhat_g entities of level g},  nonconformity = rank of o among its own level
Both give P(o in C | l(o)=g) >= 1-alpha under within-level exchangeability, and coverage is exactly 'o in C'.
Ordering: 4-seed z-score ensemble over the union of candidates (lib_ens), then non-candidates by popularity as an
answer of r before t, then by global answer count before t (facts strictly before t only). Newcomer layer omitted.
Levels of every entity c from facts strictly before t: W3 (s,r,c) seen; W2 c a neighbour of s; W1 two hops; W0 seen;
Wn never seen. Usage: python3 implementable.py NAME cand_s0.pkl cand_s1.pkl cand_s2.pkl cand_s3.pkl"""
import sys, types, pickle, json, time, numpy as np
from collections import defaultdict
ev = types.ModuleType("ev"); exec(compile(open("work/dglcheck/lh/evlib.py").read(), "evlib", "exec"), ev.__dict__)
raw = "work/dglcheck/lh/age/raw"
name, files = sys.argv[1], sys.argv[2:]
D = ev.load_dataset(raw, name); NE, NR = D["NE"], D["NR"]
allf = np.vstack([ev.with_inverse(D["splits"][k], NR) for k in ("train", "valid", "test")])
allf = allf[np.argsort(allf[:, 3], kind="stable")]
truth = defaultdict(set)
for s, r, o, t in allf: truth[(int(s), int(r), int(t))].add(int(o))
dumps = [pickle.load(open(f, "rb")) for f in files]
def combine(lists):
    U = np.unique(np.concatenate([c for c, _ in lists])); tot = np.zeros(len(U))
    for c, sc in lists:
        z = (sc - sc.mean()) / (sc.std() + 1e-9); v = np.full(len(U), z.min() - 1.0); v[np.searchsorted(U, c)] = z; tot += v
    return U, tot / len(lists)
LV = np.array([3, 2, 1, 0, -1])
def process(split):
    Q = [q[:4] for q in dumps[0][f"{split}_cand"]]
    order = np.argsort([q[3] for q in Q], kind="stable")
    adj = np.zeros((NE, NE), bool); seen = np.zeros(NE, bool); tri = defaultdict(set)
    relc = np.zeros((2 * NR, NE), np.int64); glob = np.zeros(NE, np.int64)
    i = 0; cache = {}
    Rg = np.zeros(len(Q)); Rw = np.zeros(len(Q)); Lo = np.zeros(len(Q), int)
    lev_rank = [None] * len(Q)   # per question: for each level, array of global ranks of its entities (sorted)
    for j in order:
        s, r, o, t = map(int, Q[j])
        while i < len(allf) and allf[i, 3] < t:
            S, Rr, O, T = map(int, allf[i]); adj[S, O] = True; seen[S] = seen[O] = True; tri[(S, Rr)].add(O)
            relc[Rr, O] += 1; glob[O] += 1; i += 1
        key = (s, t)
        if key not in cache:
            cache.clear()
            nb = adj[s]; w1 = adj[np.nonzero(nb)[0]].any(0) if nb.any() else np.zeros(NE, bool)
            cache[key] = (nb.copy(), w1)
        nb, w1 = cache[key]
        lev = np.full(NE, -1); lev[seen] = 0; lev[w1] = 1; lev[nb] = 2
        w3 = list(tri.get((s, r), ())); lev[w3] = 3
        U, sc = combine([(d[f"{split}_cand"][j][4], d[f"{split}_cand_score"][j]) for d in dumps])
        key1 = np.full(NE, -np.inf); key1[U] = sc            # candidates first by ensemble score
        pop = relc[r].astype(np.float64) * 1e7 + glob        # then non-candidates by popularity
        filt = np.ones(NE, bool); f = list(truth[(s, r, t)] - {o}); filt[f] = False
        cand = np.zeros(NE, bool); cand[U] = True
        # composite order: (is_candidate, score or popularity); ranks with ties half
        val = np.where(cand, 1e18 + key1, pop)               # candidate scores are offset above every popularity
        v = val[filt]; e = np.nonzero(filt)[0]
        so = val[o]
        Rg[j] = 1 + (v > so).sum() + ((v == so).sum() - 1) / 2
        lo = lev[o]; Lo[j] = lo
        m = lev[e] == lo
        Rw[j] = 1 + (v[m] > so).sum() + ((v[m] == so).sum() - 1) / 2
        # global ranks of every eligible entity (ordinal, ties broken by id: only needed for set sizes)
        rk = np.empty(len(v)); rk[np.argsort(-v, kind="stable")] = np.arange(1, len(v) + 1)
        lev_rank[j] = {int(g): np.sort(rk[lev[e] == g]) for g in LV}
    return np.array(Q), Rg, Rw, Lo, lev_rank
def qhat(x, a):
    n = len(x); k = int(np.ceil((n + 1) * (1 - a))); return np.inf if k > n else np.sort(x)[k - 1]
t0 = time.time()
Qv, Rgv, Rwv, Lv, LRv = process("valid"); print(name, "valid done", round(time.time() - t0), flush=True)
Qt, Rgt, Rwt, Lt, LRt = process("test"); print(name, "test done", round(time.time() - t0), flush=True)
res = {}
for a in (0.1, 0.2):
    out = {}
    # marginal and by-relation (implementable: group known at query time)
    for lab, gv, gt in (("marginal", np.zeros(len(Qv), int), np.zeros(len(Qt), int)), ("by relation", Qv[:, 1], Qt[:, 1])):
        q = {g: qhat(Rgv[gv == g], a) if (gv == g).sum() >= 20 else np.inf for g in np.unique(np.r_[gv, gt])}
        Q_ = np.array([min(q[g], NE) for g in gt]); cov = Rgt <= Q_
        out[lab] = dict(cov=float(cov.mean()), per_level={int(g): float(cov[Lt == g].mean()) for g in LV if (Lt == g).any()},
                        mean=float(Q_.mean()), median=float(np.median(Q_)))
    # witness, global-rank thresholds
    qg = {int(g): qhat(Rgv[Lv == g], a) for g in LV}
    cov = np.array([Rgt[j] <= qg[int(Lt[j])] for j in range(len(Qt))])
    size = np.array([sum(int(np.searchsorted(LRt[j][g], qg[g], side="right")) for g in qg) for j in range(len(Qt))])
    out["witness (global rank)"] = dict(cov=float(cov.mean()), per_level={int(g): float(cov[Lt == g].mean()) for g in LV},
                                        mean=float(size.mean()), median=float(np.median(size)), qhat={k: float(v) for k, v in qg.items()})
    # witness, within-level rank
    qw = {int(g): qhat(Rwv[Lv == g], a) for g in LV}
    cov = np.array([Rwt[j] <= qw[int(Lt[j])] for j in range(len(Qt))])
    size = np.array([sum(int(min(qw[g], len(LRt[j][g]))) for g in qw) for j in range(len(Qt))])
    out["witness (within-level rank)"] = dict(cov=float(cov.mean()), per_level={int(g): float(cov[Lt == g].mean()) for g in LV},
                                             mean=float(size.mean()), median=float(np.median(size)), qhat={k: float(v) for k, v in qw.items()})
    res[str(a)] = out
    for k, v in out.items():
        print(name, a, f"{k:28s} cov {v['cov']:.3f} worst {min(v['per_level'].values()):.2f} levels "
              + " ".join(f"{v['per_level'].get(g, float('nan')):.2f}" for g in LV) + f" | mean {v['mean']:.0f} median {v['median']:.0f}", flush=True)
json.dump(res, open(f"not_in_paper/prediction_sets_v2/impl_{name}.json", "w"), indent=1)
