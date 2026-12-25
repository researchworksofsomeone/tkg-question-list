
# ======================================================================================================
# FINAL-CONFIGURATION ABLATION (the component table on the cross-fitted 100k-question setup, an explicit
# cross-fitting ablation, and a structure-only row). Appended to the closure-ensemble library; nothing above changes.
# ======================================================================================================
import copy

NAME_COLS = ["name_cell_group", "name_cell_role", "same_group", "same_role"]
NEURAL_COLS = ["neural", "neural_top50", "graph", "graph_top50"]
ARMS = {  # arm -> features switched off (zeroed). Every arm sees the same candidates, except structure_only.
    "full": [],
    "no_neural": NEURAL_COLS,
    "no_graph_cell": ["graph", "graph_top50"],
    "no_complex_cell": ["neural", "neural_top50"],
    "no_name_cells": NAME_COLS,
    "no_two_hop": ["two_hop"],
    "no_rule_cells": ["rule1"],
    "no_recency": ["log_dt_same", "log_dt_any"],
    "no_popularity": ["pop_rel", "pop_any"],
    "cells_only_recurrency": ["rule1", "two_hop", "pop_rel", "pop_any"] + NAME_COLS + NEURAL_COLS,
    "neural_only": [f for f in FEATURES if f not in NEURAL_COLS],
    # no entity names anywhere: name cells zeroed AND the candidates that only the name-group cell proposed are
    # removed, in training and in scoring (an answer found only through names then counts as a miss, RR = 0)
    "structure_only": NAME_COLS,
    # cross-fitting ablations: same questions, same candidates, same test-time cells as "full"; only the neural
    # columns of the TRAINING rows change.
    #   stale: cells trained once on facts before T0 (no refresh between blocks; the K = 1 protocol)
    #   insample: cells trained on every fact before the first valid/test step, so training rows are in-sample
    "no_crossfit_stale": [],
    "no_crossfit_insample": [],
    # capacity curve (witness-sufficiency test): the same rows and features, rankers of fixed small size
    "tiny_100x2": [],                  # depth-1 trees: an additive model (GAM), no interactions (run log #137)
    "tiny_10x4": [],
    "tiny_30x4": [],
    "tiny_100x4": [],
    "tiny_100x8": [],
    "tiny_100x4_no_neural": NEURAL_COLS,
    # exact model classes of Lemma 1 (run log #140): max_depth=2 trees sum to exactly a GA2M (pairwise interactions);
    # stumps sum to exactly a GAM. Same budget as the full ranker (400 trees).
    "ga2m_400xd2": [],
    "gam_400x2": [],
}
CAPACITY = {"tiny_100x2": (100, 2), "tiny_10x4": (10, 4), "tiny_30x4": (30, 4), "tiny_100x4": (100, 4), "tiny_100x8": (100, 8),
            "tiny_100x4_no_neural": (100, 4),
            "ga2m_400xd2": (400, 4, 2), "gam_400x2": (400, 2)}
# (trees, leaves[, max_depth]); learning rate 0.1, fixed before any run. No max_depth = LightGBM's default (-1).
STRUCT_ARMS = ("structure_only",)
CROSSFIT_ARMS = {"no_crossfit_stale": "stale", "no_crossfit_insample": "insample"}


def neural_columns(Z, GV, s, rh, sel):
    """The four neural feature columns (ComplEx score, its top-50 flag, graph score, its top-50 flag) for candidates
    `sel` of question (s, rh), computed exactly as EventCells.features does from full entity score vectors."""
    out = np.zeros((len(sel), 4), np.float32)
    if Z is not None:
        a, b, c, d = Z["Er"][s], Z["Ei"][s], Z["Rr"][rh], Z["Ri"][rh]
        e = ((a * c - b * d) @ Z["Er"].T + (a * d + b * c) @ Z["Ei"].T).astype(np.float32)
        out[:, 0] = e[sel]
        out[:, 1] = e[sel] >= np.partition(e, -50)[-50]
    if GV is not None:
        out[:, 2] = GV[sel]
        out[:, 3] = GV[sel] >= np.partition(GV, -50)[-50]
    return out


def training_neural_columns(TQ, Z, G, snaps, log, what, batch=2048):
    """Neural columns for every stored training question (s, rh, t, candidates), from cells Z (ComplEx) and G (graph
    forecaster), batched per time step. Returns one (n_candidates, 4) array per question, in TQ order."""
    t0 = time.time()
    byt = defaultdict(list)
    for i, (s, rh, t, sel) in enumerate(TQ):
        byt[int(t)].append(i)
    res = [None] * len(TQ)
    for t in sorted(byt):
        idx = byt[t]
        for j in range(0, len(idx), batch):
            ii = idx[j:j + batch]
            GV = None
            if G is not None:
                GV = G.scores_at(snaps, t, np.array([TQ[i][0] for i in ii]), np.array([TQ[i][1] for i in ii]))
            for qi, i in enumerate(ii):
                s, rh, _, sel = TQ[i]
                res[i] = neural_columns(Z, GV[qi] if GV is not None else None, int(s), int(rh), sel)
    log(f"  {what}: neural columns for {len(TQ)} training questions in {time.time() - t0:.0f}s")
    return res


def run_dataset_abl(D, cfg, log, device="cpu", progress_every=50, ck=None):
    """run_dataset with the final-configuration ablation arms. The "full" arm is exactly run_dataset's "full" arm (same
    seed, candidates, features, cross-fitting and ranker), so it must reproduce the earlier runs."""
    import lightgbm as lgb
    rng = np.random.default_rng(cfg["seed"])
    t_start = time.time()
    M = EventCells(D, lam=cfg["lam"], window=cfg["window"], hist_cap=cfg["hist_cap"], hop_k=cfg["hop_k"],
                    n_cand=cfg["n_cand"], log=log)
    tfirst = int(min(M.va[:, 3].min(), M.te[:, 3].min()))
    T0 = int(np.quantile(M.tr[:, 3], cfg["ranker_train_quantile"]))
    K = int(cfg.get("crossfit_folds", 1))
    bounds = [int(b) for b in np.linspace(T0, tfirst, K + 1)[:-1]] if K > 1 else [T0]
    cst = ck.load("rule_conf") if ck is not None else None
    if cst is not None:
        M.conf = cst["conf"]
        rng.bit_generator.state = cst["rng"]
    else:
        M.learn_rule_confidence(cfg["conf_queries"], rng, T0)
        if ck is not None:
            ck.save("rule_conf", dict(conf=M.conf, rng=rng.bit_generator.state))
    log(f"  {D['name']}: {M.NE} entities, {M.NR2 // 2} relations, {D['NT']} time steps; "
        f"name groups {M.NG}, roles {M.NRo}; T0={T0}, first valid/test step {tfirst}; {len(ARMS)} arms")
    S = ck.load("stream") if ck is not None else None
    timing = S["timing"] if S is not None else {}
    t_begin = S["t_next"] if S is not None else 0
    Z_stale = None
    if cfg["neural"] and t_begin <= tfirst:
        t0 = time.time()
        Z_stale = train_complex(M.tr[M.tr[:, 3] < T0], M.NE, M.NR2, cfg["dim"], cfg["epochs"], device, cfg["seed"], log,
                                ck=ck, name="complex_stale")
        timing.setdefault("neural_train_s", time.time() - t0)
        M.set_embedding(Z_stale)
    G = G_stale = None
    if cfg.get("graph"):
        snaps = snapshots(M.allf)
        G = RecurrentGraphForecaster(M.NE, M.NR2, dim=cfg["graph_dim"], k=cfg["graph_k"], device=device, seed=cfg["seed"])
        t1 = time.time()
        G.fit(snaps, 1, T0, cfg["graph_epochs"], log, ck=ck, name="graph_stale")
        timing.setdefault("graph_train_s", time.time() - t1)
        if t_begin <= tfirst:                 # a frozen copy of the stale graph cell, for the no_crossfit_stale arm
            _st = rng_state()                 # building a model reseeds torch; restore so "full" is unchanged
            G_stale = RecurrentGraphForecaster(M.NE, M.NR2, dim=cfg["graph_dim"], k=cfg["graph_k"], device=device,
                                               seed=cfg["seed"])
            G_stale.net.load_state_dict(copy.deepcopy(G.net.state_dict()))
            set_rng_state(_st)
    else:
        snaps = None
    q = M.tr[(M.tr[:, 3] >= T0) & (M.tr[:, 3] < tfirst)]
    q = q[rng.choice(len(q), min(cfg["ranker_queries"], len(q)), replace=False)]
    byt = defaultdict(list)
    for k, Q in (("train", q), ("valid", M.va), ("test", M.te)):
        for row in Q:
            byt[int(row[3])].append((k, row))
    TX, TY, TG, TN, TQ = [], [], [], [], []      # features, labels, group sizes, name-only flags, (s, rh, t, cands)
    models = {}
    out = {k: dict(rr={a: [] for a in ARMS}, slice=[], recall=[], recall_struct=[], graph_raw=[])
           for k in ("valid", "test")}
    n_parts, n_saved = 0, 0
    if S is not None:
        out, n_parts = S["out"], S["n_parts"]
        if t_begin <= tfirst:
            for i in range(n_parts):
                P = ck.load(f"arbiter_rows_{i}")
                TX += P["X"]; TY += P["Y"]; TG += P["G"]; TN += P["N"]; TQ += P["Q"]
            n_saved = len(TG)
        for t in range(t_begin):
            M.add_time(t)
        log(f"  {D['name']}: resumed the scoring stream at step {t_begin}/{D['NT']} from the bucket")
    fidx = {f: i for i, f in enumerate(FEATURES)}
    ncol = [fidx[f] for f in NEURAL_COLS]

    def fold_models(k):
        b = bounds[k]
        if cfg["neural"]:
            M.set_embedding(train_complex(M.tr[M.tr[:, 3] < b], M.NE, M.NR2, cfg["dim"], cfg["epochs"], device,
                                          cfg["seed"], log, ck=ck, name=f"complex_cf{k}"))
        if G is not None:
            G.fit(snaps, 1, b, cfg.get("graph_cf_epochs", cfg["graph_refit_epochs"]), log, ck=ck, name=f"graph_cf{k}")

    def fit_arm(arm, X, Y, groups):
        nseed = cfg["ranker_seeds"] if arm in cfg["multi_seed_arms"] else 1
        spec = CAPACITY.get(arm, (cfg["trees"], 63))
        n_trees, n_leaves = spec[0], spec[1]
        depth = spec[2] if len(spec) > 2 else -1
        lr = 0.1 if arm in CAPACITY else 0.05
        return [lgb.LGBMRanker(objective="lambdarank", n_estimators=n_trees, learning_rate=lr,
                               num_leaves=n_leaves, max_depth=depth, min_child_samples=50, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.9, random_state=cfg["seed"] + j, verbose=-1,
                               deterministic=True, force_row_wise=True).fit(X, Y, group=groups) for j in range(nseed)]

    def refit_cells():
        if G is not None and cfg["neural_refit"]:
            t1 = time.time()
            G.fit(snaps, 1, tfirst, cfg["graph_refit_epochs"], log, ck=ck, name="graph_refit")
            timing.setdefault("graph_refit_s", time.time() - t1)
        if cfg["neural"] and cfg["neural_refit"]:
            t1 = time.time()
            M.set_embedding(train_complex(M.tr, M.NE, M.NR2, cfg["dim"], cfg["epochs"], device, cfg["seed"], log,
                                          ck=ck, name="complex_refit"))
            timing.setdefault("neural_refit_s", time.time() - t1)
        elif cfg["neural"] and t_begin > tfirst:
            M.set_embedding(train_complex(M.tr[M.tr[:, 3] < T0], M.NE, M.NR2, cfg["dim"], cfg["epochs"], device,
                                          cfg["seed"], log, ck=ck, name="complex_stale"))

    def at_tfirst():
        """Fit every arm's arbiter (each saved as soon as it is fitted), then refresh the cells for valid/test.
        The refreshed cells are trained first, because no_crossfit_insample needs them on the training rows; the
        order changes nothing for the other arms (their training rows are fixed before this point)."""
        t0 = time.time()
        has_neural = bool(cfg["neural"] or cfg.get("graph"))
        todo = []
        for arm in ARMS:
            if arm == "neural_only" and not has_neural:
                continue
            if arm == "no_graph_cell" and not cfg.get("graph"):
                continue
            if arm == "no_complex_cell" and not cfg["neural"]:
                continue
            if arm in CROSSFIT_ARMS and not (has_neural and K > 1):
                continue
            R = ck.load(f"arbiter_{arm}") if ck is not None else None
            if R is not None:
                models[arm] = R
            else:
                todo.append(arm)
        n_loaded = len(models)
        alt = {}
        if todo and any(a in CROSSFIT_ARMS for a in todo):
            if "no_crossfit_stale" in todo:
                if (cfg["neural"] and Z_stale is None) or (G is not None and G_stale is None):
                    raise RuntimeError("stale cells are missing for no_crossfit_stale (resume past T0 without them)")
                alt["stale"] = training_neural_columns(TQ, Z_stale, G_stale, snaps, log, "stale cells (trained before T0)")
        refit_cells()
        if "no_crossfit_insample" in todo:
            alt["insample"] = training_neural_columns(TQ, M.emb, G, snaps, log,
                                                      "refreshed cells (trained on every fact before the first test step)")
        if todo:
            if not TG:
                raise RuntimeError(f"arms {todo} still need fitting but no training rows are loaded")
            X, Y = np.vstack(TX), np.concatenate(TY)
            Nf = np.concatenate(TN)
            TX.clear()
            log(f"  arbiter rows: {len(TG)} questions, {len(Y)} candidate rows, {X.nbytes / 2**30:.2f} GB")
            for arm in todo:
                t1 = time.time()
                cols = [fidx[f] for f in ARMS[arm]]
                saved = X[:, cols].copy() if cols else None
                if cols:
                    X[:, cols] = 0
                if arm in STRUCT_ARMS:          # drop the name-only candidates; group sizes shrink accordingly
                    keep = ~Nf
                    cuts = np.cumsum([0] + list(TG))
                    g2 = [int(keep[cuts[i]:cuts[i + 1]].sum()) for i in range(len(TG))]
                    Xs, Ys = X[keep], Y[keep]
                    nz = [g for g in g2 if g > 0]
                    models[arm] = fit_arm(arm, Xs, Ys, nz)
                    del Xs, Ys
                elif arm in CROSSFIT_ARMS:
                    savedn = X[:, ncol].copy()
                    X[:, ncol] = np.vstack(alt[CROSSFIT_ARMS[arm]])
                    models[arm] = fit_arm(arm, X, Y, TG)
                    X[:, ncol] = savedn
                    del savedn
                else:
                    models[arm] = fit_arm(arm, X, Y, TG)
                if cols:
                    X[:, cols] = saved
                del saved
                timing[f"fit_{arm}_s"] = time.time() - t1
                if ck is not None:
                    ck.save(f"arbiter_{arm}", models[arm])
                log(f"    arm {arm}: fitted in {time.time() - t1:.0f}s")
            del X, Y, Nf
        alt.clear()
        timing.setdefault("at_tfirst_s", time.time() - t0)
        log(f"  arbiters ready at step {tfirst}: {len(models) - n_loaded} fitted on {len(TG)} questions, "
            f"{n_loaded} loaded from the bucket")
        TX.clear(); TY.clear(); TN.clear(); TQ.clear()
        gc.collect()

    if t_begin > tfirst:
        if G is not None:
            for k in range(1, len(bounds)):
                G.fit(snaps, 1, bounds[k], cfg.get("graph_cf_epochs", cfg["graph_refit_epochs"]), log, ck=ck, name=f"graph_cf{k}")
        at_tfirst()
    elif t_begin > bounds[0]:
        for k in range(1, len(bounds)):
            if bounds[k] <= t_begin:
                fold_models(k)
    t0 = time.time()
    for t in range(t_begin, D["NT"]):
        if t in bounds[1:] and t < tfirst:
            fold_models(bounds.index(t))
        if t == tfirst:
            at_tfirst()
        pend = []
        todo = byt.get(t, [])
        GV = None
        if G is not None and todo:
            GV = G.scores_at(snaps, t, np.array([r[1][0] for r in todo]), np.array([r[1][1] for r in todo]))
        for qi, (k, (s, rh, o, _)) in enumerate(todo):
            gv = GV[qi] if GV is not None else None
            if gv is not None and k != "train":
                g2 = gv.copy()
                g2[list(M.truth[(int(s), int(rh), int(t))] - {int(o)})] = -1
                out[k]["graph_raw"].append(1.0 / (1 + (g2 > g2[o]).sum()))
            sel, F = M.features(s, rh, t, gv)
            nonly = M.last_name_only
            filt = M.truth[(int(s), int(rh), int(t))] - {int(o)}
            keep = np.fromiter((c not in filt for c in sel), bool, len(sel))
            F, yy, nonly = F[keep], (sel[keep] == o).astype(np.int8), nonly[keep]
            if k == "train":
                TX.append(F); TY.append(yy); TG.append(len(yy)); TN.append(nonly)
                TQ.append((int(s), int(rh), int(t), sel[keep].astype(np.int32)))
                continue
            pend.append((k, F, yy, nonly, M.slice_of(s, rh, o, t)))
        if pend:
            FF = np.vstack([p[1] for p in pend])
            cuts = np.cumsum([0] + [len(p[2]) for p in pend])
            scores = {}
            for arm, ms in models.items():
                Fa = FF.copy()
                Fa[:, [fidx[f] for f in ARMS[arm]]] = 0
                scores[arm] = np.mean([m.predict(Fa) for m in ms], axis=0)
            for i, (k, F, yy, nonly, sl) in enumerate(pend):
                o_ = out[k]
                o_["slice"].append(sl)
                o_["recall"].append(bool(yy.any()))
                o_["recall_struct"].append(bool(yy[~nonly].any()))
                for arm in models:
                    sc = scores[arm][cuts[i]:cuts[i + 1]]
                    if arm in STRUCT_ARMS:
                        o_["rr"][arm].append(rank_of(sc[~nonly], yy[~nonly]))
                    else:
                        o_["rr"][arm].append(rank_of(sc, yy))
        M.add_time(t)
        if progress_every and t % progress_every == 0:
            log(f"    {D['name']} step {t}/{D['NT']} ({time.time() - t0:.0f}s)")
        if ck is not None and t + 1 < D["NT"] and (ck.due("stream") or t + 1 == tfirst):
            if t < tfirst and len(TG) > n_saved:
                ck.save(f"arbiter_rows_{n_parts}", dict(X=TX[n_saved:], Y=TY[n_saved:], G=TG[n_saved:],
                                                         N=TN[n_saved:], Q=TQ[n_saved:]))
                n_parts, n_saved = n_parts + 1, len(TG)
            ck.save("stream", dict(t_next=t + 1, out=out, n_parts=n_parts, timing=timing))
    timing["stream_s"] = timing.get("stream_s", 0.0) + time.time() - t0
    summary = dict(dataset=D["name"], cfg=cfg, timing=timing, n_entities=M.NE, n_relations=M.NR2 // 2,
                   name_groups=M.NG, name_roles=M.NRo, T0=T0, tfirst=tfirst, results={}, arms=list(models),
                   resumed_from_step=int(t_begin) if t_begin else None)
    arrays = {}
    for k in ("valid", "test"):
        summary["results"][k] = {}
        for arm, rr in out[k]["rr"].items():
            if arm not in models:
                continue
            m = metrics(rr, out[k]["slice"])
            if k == "test":
                m["MRR_CI95"] = boot_ci(rr)
            summary["results"][k][arm] = m
            arrays[f"{k}_{arm}"] = np.asarray(rr, np.float32)
        summary["results"][k]["candidate_recall"] = float(np.mean(out[k]["recall"]))
        summary["results"][k]["candidate_recall_structure_only"] = float(np.mean(out[k]["recall_struct"]))
        if out[k]["graph_raw"]:
            summary["results"][k]["graph_forecaster_alone"] = metrics(out[k]["graph_raw"], out[k]["slice"])
            arrays[f"{k}_graph_raw"] = np.asarray(out[k]["graph_raw"], np.float32)
        arrays[f"{k}_slice"] = np.asarray(out[k]["slice"])
    summary["timing"]["total_s"] = time.time() - t_start
    return summary, arrays
