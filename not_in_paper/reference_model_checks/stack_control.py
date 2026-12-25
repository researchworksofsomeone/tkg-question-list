"""Fair stacking control (ICEWS14). One candidate set and one cell set (witness-transfer cells, RAW + UF) for
every stacker. LambdaRank (200 trees, 63 leaves) fitted on VALID questions, scored once on TEST. Stackers:
 cells only | cells + CognTKE score | cells + our closure-learner score | cells + both. Time-aware filter, ties half."""
import sys, pickle, copy, time, numpy as np, lightgbm as lgb
sys.path.insert(0, "not_in_paper/transfer")
import wt_lib as wt
ds = "ICEWS14"; cfg = dict(wt.CFG)
R = pickle.load(open(f"work/wtreal/rows/{ds}.pkl", "rb"))
Z = dict(np.load("work/dglcheck/lh/age/bl/cogntke_ICEWS14_seed2_best.npz"))
C = pickle.load(open("work/hits/cands_ICEWS14_seed1.pkl", "rb"))
def ext(split):
    q = Z[f"{split}_query"].copy(); q[:, 3] -= 1
    cog = {tuple(k): (Z[f"{split}_top_idx"][i], Z[f"{split}_top_score"][i]) for i, k in enumerate(q.tolist())}
    ours = {tuple(int(v) for v in x[:4]): (np.asarray(x[4]), np.asarray(sc)) for x, sc in zip(C[f"{split}_cand"], C[f"{split}_cand_score"])}
    return cog, ours
def build(split):
    D = wt.load_dataset("/tmp/regcn_data", ds); Dv = copy.deepcopy(D)
    if split == "valid":
        Dv["splits"] = {"train": D["splits"]["train"], "valid": D["splits"]["valid"][:0], "test": D["splits"]["valid"]}
    Dv["NT"] = int(Dv["splits"]["test"][:, 3].max()) + 1
    M = wt.WitnessCells(Dv, cfg); M.conf = R["conf"]; cog, ours = ext(split)
    byt = {}
    for i, row in enumerate(M.te.tolist()): byt.setdefault(row[3], []).append(row)
    Xs, Ys, Gs, miss = [], [], [], 0
    for t in range(Dv["NT"]):
        for (s, r, o, _) in byt.get(t, []):
            sel, FR, FU = M.features(s, r, t); filt = M.truth[(s, r, t)] - {o}
            keep = np.fromiter((c not in filt for c in sel.tolist()), bool, len(sel)); sel = sel[keep]
            k = (int(s), int(r), int(o), int(t))
            ci, cs = cog.get(k, (np.zeros(0, int), np.zeros(0))); oi, os_ = ours.get(k, (np.zeros(0, int), np.zeros(0)))
            if k not in cog or k not in ours: miss += 1
            cmap = dict(zip(ci.tolist(), cs.tolist())); omap = dict(zip(oi.tolist(), os_.tolist()))
            cmin = cs.min() - 1 if len(cs) else -1.0; omin = os_.min() - 1 if len(os_) else -1.0
            cg = np.array([cmap.get(c, cmin) for c in sel.tolist()]); og = np.array([omap.get(c, omin) for c in sel.tolist()])
            extra = np.c_[cg, np.isin(sel, ci), og, np.isin(sel, oi)]
            Xs.append(np.hstack([FR[keep], FU[keep][:, :wt.N_UF], extra]).astype(np.float32)); Ys.append((sel == o).astype(np.int8)); Gs.append(len(sel))
        M.add_time(t)
    print(f"{split}: {len(Gs)} questions, {sum(Gs)} rows, keys missing from a dump: {miss}", flush=True)
    return np.vstack(Xs), np.concatenate(Ys), np.array(Gs)
t0 = time.time(); Xv, Yv, Gv = build("valid"); Xt, Yt, Gt = build("test"); print(f"features {(time.time()-t0)/60:.1f} min", flush=True)
nb = Xv.shape[1] - 4
cols = {"cells only": list(range(nb)), "cells + CognTKE": list(range(nb)) + [nb, nb + 1],
        "cells + ours": list(range(nb)) + [nb + 2, nb + 3], "cells + ours + CognTKE": list(range(nb + 4)),
        "CognTKE score alone": [nb, nb + 1], "ours score alone": [nb + 2, nb + 3]}
ct = np.r_[0, np.cumsum(Gt)]
for name, cc in cols.items():
    t0 = time.time()
    if "alone" in name:
        s = Xt[:, cc[0]].astype(np.float64)
    else:
        m = lgb.LGBMRanker(n_estimators=200, num_leaves=63, learning_rate=0.05, subsample=0.8, subsample_freq=1, random_state=0, n_jobs=4, verbose=-1)
        m.fit(Xv[:, cc], Yv, group=Gv); s = m.predict(Xt[:, cc])
    rr = np.array([wt.rr_tiehalf(s[ct[j]:ct[j+1]], Yt[ct[j]:ct[j+1]]) for j in range(len(Gt))])
    print(f"TEST {name:26s} MRR {100*rr.mean():.2f} (in-closure answers only; {(time.time()-t0)/60:.1f} min)", flush=True)
