# ======================================================================================================
# EXPERT ARBITER: our closure learner and FreqDiff as experts, arbitrated per question (fitted on VALID)
# ======================================================================================================
# Candidates per question: the closure learner's candidates  ∪  FreqDiff's top-K. Features: each expert's score, rank
# and presence, and the query-time cells FreqDiff lacks (#64): gap from the subject's last event to the query time,
# whether the candidate is inside FreqDiff's 64-event window, ever in the subject's history, days since the pair last
# met. FreqDiff's score of the TRUE object is never read (only its top-500 list), so no label leaks. Neither expert
# trained on valid, so fitting the arbiter on valid and testing on test is clean.
BLEND_FEATURES = ["our_s", "our_in", "our_rk", "fd_s", "fd_in", "fd_rk", "fd_gap1", "log_gap_q", "in_win64", "in_hist",
                  "log_dt_pair", "hist_len", "our_top_margin", "fd_top_margin"]
BLEND_ARMS = {"blend": list(range(14)), "blend_scores_only": [0, 1, 2, 3, 4, 5, 6, 12, 13],
              "freqdiff_plus_query_time_cells": [3, 4, 5, 6, 7, 8, 9, 10, 11, 13]}


def _names_file(p):
    norm = lambda x: (x[1:-1] if len(x) > 1 and x[0] == x[-1] == '"' else x).replace('""', '"')
    d = {}
    for line in open(p, encoding="utf-8"):
        a = line.rstrip("\r\n").split("\t")
        if len(a) >= 2:
            d[int(a[1])] = norm(a[0])
    return d


def freqdiff_id_maps(fd_dir, rg_dir):
    """FreqDiff numbers entities and relations differently from the RE-GCN release; the facts are identical (checked
    for ICEWS14/18/05-15 and GDELT), so map by name. Two ICEWS14 names differ only by CSV quoting."""
    fe, fr = _names_file(os.path.join(fd_dir, "entity2id.txt")), _names_file(os.path.join(fd_dir, "relation2id.txt"))
    re_, rr_ = _names_file(os.path.join(rg_dir, "entity2id.txt")), _names_file(os.path.join(rg_dir, "relation2id.txt"))
    ie, ir = {v: k for k, v in re_.items()}, {v: k for k, v in rr_.items()}
    if len(ie) != len(re_) or len(ie) != len(fe):
        raise RuntimeError("entity names are not unique or the two releases differ; the name join is not safe")
    e_map = np.array([ie[fe[i]] for i in range(len(fe))], np.int64)
    r_map = np.array([ir[fr[i]] for i in range(len(fr))], np.int64)
    raw_t = np.unique(np.concatenate([np.loadtxt(os.path.join(rg_dir, f"{k}.txt"), dtype=np.int64, usecols=3, ndmin=1)
                                      for k in ("train", "valid", "test")]))
    tix = {int(t): i for i, t in enumerate(raw_t)}       # load_dataset re-indexes time stamps; FreqDiff keeps raw ones
    return e_map, r_map, len(rr_), tix


def _fd_index(F, e_map, r_map, NR, tix):
    idx = defaultdict(list)
    for i, ((s, r, o), t) in enumerate(zip(F["spo"], F["t"])):
        r2 = int(r_map[int(r) % NR]) + (NR if int(r) >= NR else 0)
        idx[(int(e_map[s]), r2, int(e_map[o]), tix[int(t)])].append(i)
    return idx


def _blend_rows(M, s, r, o, t, sel, osc, F, i, e_map, kfd):
    NE = M.NE
    fix, fsc = e_map[F["ix"][i][:kfd]], F["sc"][i][:kfd]
    filt = M.truth[(s, r, t)] - {o}
    keep = np.fromiter((int(c) not in filt for c in fix), bool, len(fix))
    fix, fsc = fix[keep], fsc[keep]
    cand = np.unique(np.concatenate([sel, fix]))
    pos = {int(c): j for j, c in enumerate(cand)}
    X = np.zeros((len(cand), len(BLEND_FEATURES)), np.float32)
    oj = np.array([pos[int(c)] for c in sel], int)
    X[:, 0] = (osc.min() if len(osc) else 0) - 1; X[oj, 0] = osc; X[oj, 1] = 1
    ork = np.empty(len(osc)); ork[np.argsort(-osc)] = np.arange(1, len(osc) + 1)
    X[:, 2] = np.log1p(1000); X[oj, 2] = np.log1p(ork)
    fj = np.array([pos[int(c)] for c in fix], int)
    X[:, 3] = (fsc.min() if len(fsc) else 0) - 1
    if len(fj):
        X[fj, 3] = fsc; X[fj, 4] = 1; X[fj, 5] = np.log1p(np.arange(1, len(fj) + 1))
    X[:, 5] = np.where(X[:, 4] == 1, X[:, 5], np.log1p(1000))
    X[:, 6] = (fsc[0] - X[:, 3]) if len(fsc) else 0
    h = M.A[M.starts[s]:M.starts[s + 1]]
    h = h[:np.searchsorted(h[:, 3], t)]
    X[:, 7] = np.log1p(t - h[-1, 3]) if len(h) else np.log1p(1e4)
    if len(h):
        X[:, 8] = np.isin(cand, h[-64:, 2]); X[:, 9] = np.isin(cand, h[:, 2])
        last = np.full(NE, 1e4); np.minimum.at(last, h[:, 2], t - h[:, 3]); X[:, 10] = np.log1p(last[cand])
    else:
        X[:, 10] = np.log1p(1e4)
    X[:, 11] = np.log1p(len(h))
    so = np.sort(osc)
    X[:, 12] = (so[-1] - so[-2]) if len(so) > 1 else 0
    X[:, 13] = (fsc[0] - fsc[1]) if len(fsc) > 1 else 0
    return X, (cand == o).astype(np.int8)


def _rr(sc, y):
    if not y.any():
        return 0.0
    v = sc[y == 1][0]
    return 1.0 / (1 + (sc > v).sum() + 0.5 * ((sc == v).sum() - 1))


def expert_arbiter(D, cands, fd_dumps, fd_dir, rg_dir, log, kfd=50, max_fit_questions=60000, seed=0, trees=300):
    """Fit the expert arbiter on valid, score test. Returns (summary, per-question arrays)."""
    import lightgbm as lgb
    M = EventCells(D)
    e_map, r_map, NR, tix = freqdiff_id_maps(fd_dir, rg_dir)
    rng = np.random.default_rng(seed)
    res = {}
    # ---- fit on (a sample of) valid
    Fv = fd_dumps["valid"]
    iv = _fd_index(Fv, e_map, r_map, NR, tix)
    Cv = cands["valid_cand"]
    pick = np.sort(rng.choice(len(Cv), min(max_fit_questions, len(Cv)), replace=False))
    XS, YS, GS = [], [], []
    for q in pick:
        s, r, o, t, sel = Cv[q]
        i = iv[(s, r, o, t)][0]
        X, y = _blend_rows(M, s, r, o, t, sel, cands["valid_cand_score"][q], Fv, i, e_map, kfd)
        XS.append(X); YS.append(y); GS.append(len(y))
    X, Y = np.vstack(XS), np.concatenate(YS)
    del XS, YS
    models = {}
    for arm, cols in BLEND_ARMS.items():
        models[arm] = lgb.LGBMRanker(objective="lambdarank", n_estimators=trees, learning_rate=0.05, num_leaves=31,
                                     min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                                     random_state=seed, verbose=-1, deterministic=True, force_row_wise=True
                                     ).fit(X[:, cols], Y, group=GS)
    log(f"    expert arbiter fitted on {len(GS)} valid questions ({len(Y)} rows)")
    del X, Y
    # ---- score test, streaming (no big matrix kept)
    Ft = fd_dumps["test"]
    it = _fd_index(Ft, e_map, r_map, NR, tix)
    rr = {a: [] for a in models}
    ours, fd, keys, recall = [], [], [], []
    for q, (s, r, o, t, sel) in enumerate(cands["test_cand"]):
        i = it[(s, r, o, t)].pop(0)
        osc = cands["test_cand_score"][q]
        X, y = _blend_rows(M, s, r, o, t, sel, osc, Ft, i, e_map, kfd)
        for arm, m in models.items():
            rr[arm].append(_rr(m.predict(X[:, BLEND_ARMS[arm]]), y))
        ours.append(_rr(osc, (sel == o).astype(np.int8)))
        fd.append(1.0 / Ft["frank"][i]); keys.append((s, r, o, t)); recall.append(bool(y.any()))
    ours, fd = np.array(ours), np.array(fd)
    arr = {a: np.array(v, np.float32) for a, v in rr.items()}
    arr.update(ours=ours.astype(np.float32), freqdiff=fd.astype(np.float32), keys=np.array(keys, np.int64))
    # ---- slices from the theory (#64)
    sl = {}
    for j, (s, r, o, t) in enumerate(keys):
        h = M.A[M.starts[s]:M.starts[s + 1]]; h = h[:np.searchsorted(h[:, 3], t)]
        if not len(h):
            k = "no_history"
        elif not (h[:, 2] == o).any():
            k = "new_pair"
        elif not (h[-64:, 2] == o).any():
            k = "outside_freqdiff_window"
        else:
            k = "inside_freqdiff_window"
        sl.setdefault(k, []).append(j)
        sl.setdefault("stale_input" if len(h) and h[-1, 3] < t - 1 else "fresh_input", []).append(j)
    summary = dict(n_test=len(keys), union_candidate_recall=float(np.mean(recall)), kfd=kfd, fit_questions=int(len(GS)),
                   test={a: float(v.mean()) for a, v in arr.items() if a != "keys"},
                   oracle=float(np.maximum(ours, fd).mean()),
                   slices={k: dict(share=len(v) / len(keys), ours=float(ours[v].mean()), freqdiff=float(fd[v].mean()),
                                   blend=float(arr["blend"][v].mean())) for k, v in sl.items()})
    return summary, arr
