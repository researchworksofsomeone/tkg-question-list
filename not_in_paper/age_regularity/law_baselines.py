"""Do Law A and the age law (Law R) hold for FreqDiff and CognTKE too? Per-question test RR of each model, joined on
(s, r, o, t); witness level, W3 age and prior repeat count computed from all facts strictly before t."""
import types, pickle, sys, numpy as np
from collections import defaultdict
ev = types.ModuleType("ev"); exec(compile(open("work/dglcheck/lh/evlib.py").read(), "evlib", "exec"), ev.__dict__)
raw = "work/dglcheck/lh/age/raw"
def witness(D):
    NR = D["NR"]
    allf = np.vstack([ev.with_inverse(D["splits"][k], NR) for k in ("train", "valid", "test")])
    allf = allf[np.argsort(allf[:, 3], kind="stable")]
    te = ev.with_inverse(D["splits"]["test"], NR); te = te[np.argsort(te[:, 3], kind="stable")]
    last, cnt, nb, seen = {}, defaultdict(int), defaultdict(set), set()
    i, W = 0, {}
    for s, r, o, t in te:
        while i < len(allf) and allf[i, 3] < t:
            S, R, O, T = map(int, allf[i])
            if last.get((S, R, O)) != T: cnt[(S, R, O)] += 1
            last[(S, R, O)] = T; nb[S].add(O); seen.update((S, O)); i += 1
        s, r, o, t = int(s), int(r), int(o), int(t)
        if (s, r, o) in last: W[(s, r, o, t)] = (3, t - last[(s, r, o)], cnt[(s, r, o)])
        elif o in nb[s]: W[(s, r, o, t)] = (2, -1, 0)
        elif any(o in nb[x] for x in nb[s]): W[(s, r, o, t)] = (1, -1, 0)
        else: W[(s, r, o, t)] = (0 if o in seen else -1, -1, 0)
    return W
def report(name, model, keys, rr, W):
    L = np.array([W[tuple(k)][0] for k in keys]); A = np.array([W[tuple(k)][1] for k in keys]); C = np.array([W[tuple(k)][2] for k in keys])
    lv = {k: round(100 * rr[L == k].mean(), 1) for k in (3, 2, 1, 0, -1) if (L == k).any()}
    m = L == 3
    X = np.c_[np.log2(A[m]), np.log2(C[m]), np.ones(m.sum())]
    b = np.linalg.lstsq(X, rr[m], rcond=None)[0]
    s1 = np.polyfit(np.log2(A[m]), rr[m], 1)[0]
    lawA = lv[3] > lv[2] > max(lv[1], lv[0]) > lv.get(-1, -1)
    print(f"{name:10s} {model:9s} MRR {100*rr.mean():5.2f} | W3 {lv[3]} W2 {lv[2]} W1 {lv[1]} W0 {lv[0]} Wn {lv.get(-1)} | Law A {'holds' if lawA else 'FAILS'} "
          f"| age slope {100*s1:+.2f}/doubling; joint: age {100*b[0]:+.2f}, count {100*b[1]:+.2f}", flush=True)
for name in sys.argv[1:] or ["ICEWS14", "ICEWS18", "ICEWS05-15"]:
    D = ev.load_dataset(raw, name); W = witness(D)
    B = pickle.load(open(f"blend_{name}.pkl", "rb")); keys = B["keys"]
    miss = sum(tuple(k) not in W for k in keys); assert miss == 0, (name, miss)
    report(name, "ours", keys, B["ours"], W); report(name, "FreqDiff", keys, B["freqdiff"], W)
    cf = {"ICEWS14": "cogntke_ICEWS14_seed2_best.npz", "ICEWS05-15": "cogntke_ICEWS05-15_seed0_best.npz"}.get(name)
    if cf:
        Z = np.load(cf)
        for sh in (1, 0):     # CognTKE's ICEWS14 files count days from 1; its ICEWS05-15 files from 0
            q = Z["test_query"].copy(); q[:, 3] -= sh
            ok = np.array([tuple(k) in W for k in q])
            if ok.all(): break
        assert ok.all(), (name, (~ok).sum())
        report(name, f"CognTKE(e{int(Z['epoch'])})", q, 1.0 / Z["test_rank_ties_half"], W)
