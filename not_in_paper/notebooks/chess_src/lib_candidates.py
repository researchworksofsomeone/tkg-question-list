# ======================================================================================================
# CANDIDATE MECHANISMS ON REAL DATA (round 2). One unit per system, after its main analysis, using the same logs
# and the same trained models. Every test has a pre-registered pass rule and a placebo where one exists.
#   T-orbit     (candidate 3)  chess: board symmetries found from orbit collisions; orbit witnesses vs model error
#   T-closure   (candidate 1)  chess: generative closure of witnessed displacements; derivability vs model error
#   T-diversity (Law C, candidates 4 and 8) all domains: distinct agreeing sub-patterns vs raw counts
#   T-holonomy  (candidate 5)  chess: curvature of the move dynamics (non-commuting move pairs) vs model error
#   T-popper    (candidates 4 and 14) all domains: a falsification learner (no gradients) against the trained models
# ======================================================================================================
CAND_TESTS = ("orbit", "closure", "diversity", "holonomy", "popper")


def _sq_maps():
    sq = np.arange(64)
    f, r = sq % 8, sq // 8
    pr = np.random.default_rng(99).permutation(64).reshape(32, 2)   # a random pairing of squares (an involution, no symmetry)
    rnd = np.empty(64, np.int64)
    rnd[pr[:, 0]], rnd[pr[:, 1]] = pr[:, 1], pr[:, 0]
    return {"file_mirror": (r * 8 + (7 - f)), "rank_mirror": ((7 - r) * 8 + f), "transpose": (f * 8 + r), "random_squares": rnd}


SQ_MAPS = _sq_maps()
SYM_TRUE = "file_mirror"           # the symmetry the theory names in advance (exact except castling)


def chess_raw_keys(S, A):
    """G1 pattern of each item as an exact integer (not a hash), in the mover's frame, so that board maps can act on it.
    Returns (key fields dict, key int64)."""
    S = np.asarray(S)
    A = np.asarray(A).astype(np.int64)
    n = len(A)
    white = S[:, 64] == 1
    drop = A[:, 0] == 64
    fs = np.where(drop, 0, A[:, 0])
    ts = A[:, 1]
    code_from = S[np.arange(n), fs].astype(np.int64)
    code_to = S[np.arange(n), ts].astype(np.int64)
    pt = np.where(drop, A[:, 2], (code_from - 1) % 6 + 1)
    pt = np.where((~drop) & (code_from == 0), 0, pt)
    fsn = np.where(drop, 64, np.where(white, fs, fs ^ 56))
    tsn = np.where(white, ts, ts ^ 56)
    promo = np.where(drop, 0, A[:, 2])
    fx, tx = fs % 8, ts % 8
    ep = (pt == 1) & (~drop) & (fx != tx) & (code_to == 0)
    own_rook = np.where(white, code_to == 4, code_to == 10)
    cas = (pt == 6) & (~drop) & ((np.abs(fx - tx) >= 2) | own_rook)
    cap = (code_to != 0) & ~cas | ep
    F = dict(pt=pt, fs=fsn, ts=tsn, promo=promo, cap=cap.astype(np.int64), ep=ep.astype(np.int64), cas=cas.astype(np.int64))
    return F, _key_of(F)


def _key_of(F, fs=None, ts=None):
    fs = F["fs"] if fs is None else fs
    ts = F["ts"] if ts is None else ts
    return ((((((F["pt"] * 65 + fs) * 64 + ts) * 8 + F["promo"]) * 2 + F["cap"]) * 2 + F["ep"]) * 2 + F["cas"]).astype(np.int64)


def map_keys(F, name):
    m = SQ_MAPS[name]
    fs = np.where(F["fs"] == 64, 64, m[np.minimum(F["fs"], 63)])
    return _key_of(F, fs=fs, ts=m[F["ts"]])


_DESC_T = np.random.default_rng(2024).integers(1, 2 ** 62, (64, 16), dtype=np.int64).astype(np.uint64)


def chess_outcome_desc(S, S2, maps=()):
    """Set-hash of the board change (square, new content) in the mover's frame, and the same change mapped by each board
    map. Two items have the same local outcome iff their hashes match (up to 2^-62 collisions)."""
    S = np.asarray(S)
    S2 = np.asarray(S2)
    white = S[:, 64] == 1
    out = {k: np.zeros(len(S), np.uint64) for k in ("id",) + tuple(maps)}
    diff = S[:, :64] != S2[:, :64]
    rows, cols = np.nonzero(diff)
    code = S2[rows, cols].astype(np.int64)
    w = white[rows]
    sqn = np.where(w, cols, cols ^ 56)
    coden = np.where(w | (code == 0), code, np.where(code <= 6, code + 6, code - 6))
    for k in out:
        sq = sqn if k == "id" else SQ_MAPS[k][sqn]
        np.add.at(out[k], rows, _DESC_T[sq, coden])
    return out


def _pool_slices(DS, idx, chunk=2_000_000):
    idx = np.sort(np.asarray(idx))
    for i in range(0, len(idx), chunk):
        yield idx[i:i + chunk]


def chess_pool_keys(DS, idx, maps=()):
    """Raw keys, mapped keys, outcome hashes and block ranks of pool items idx (chunked; RAM ~ 60 bytes per item)."""
    parts = []
    for j in _pool_slices(DS, idx):
        S = np.asarray(DS.pool["S"][j])
        F, key = chess_raw_keys(S, DS.pool["A"][j])
        d = dict(key=key, pt=F["pt"], rank=np.asarray(DS.pool["rank"][j]))
        for m in maps:
            d["key_" + m] = map_keys(F, m)
        desc = chess_outcome_desc(S, DS.pool["S2"][j], maps)
        d["desc"] = desc["id"]
        for m in maps:
            d["desc_" + m] = desc[m]
        parts.append(d)
        del S
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _count_lookup(train_keys, query_keys):
    u, c = np.unique(train_keys, return_counts=True)
    i = np.searchsorted(u, query_keys)
    i[i >= len(u)] = 0
    return np.where(u[i] == query_keys, c[i], 0)


def _pair_in(a1, a2, b1, b2):
    """For each pair (a1[i], a2[i]): is it among the pairs (b1, b2)?"""
    bk = np.unique(np.stack([b1.astype(np.uint64), b2.astype(np.uint64)], 1), axis=0)
    ak = np.stack([a1.astype(np.uint64), a2.astype(np.uint64)], 1)
    v = bk.view([("a", np.uint64), ("b", np.uint64)]).ravel()
    q = np.ascontiguousarray(ak).view([("a", np.uint64), ("b", np.uint64)]).ravel()
    i = np.searchsorted(v, q)
    i[i >= len(v)] = 0
    return v[i] == q


# ------------------------------------------------------------------------------------------- the shared regression
def added_value(y, base, new, clusters, binary, n_boot=60, seed=0, max_n=300_000, sign=-1):
    """Does `new` (n, k) explain errors beyond `base` (n, b)? Likelihood-ratio test, coefficients of the new terms with a
    cluster-bootstrap CI of their sum, and the out-of-sample gain (fit on half of the clusters, score on the other).
    sign = the predicted sign of the summed coefficient (-1: more of `new` -> fewer errors)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    n0 = len(y)
    if n0 < 50:
        return dict(n=int(n0), mean_err=float(y.mean()) if n0 else None, k_new=0, p=None, coef_sum=None, pass_=False,
                    skipped="too few items")
    idx = np.arange(n0) if n0 <= max_n else np.sort(rng.choice(n0, max_n, replace=False))
    y = y[idx]
    B = np.asarray(base, float)[idx] if base is not None and np.size(base) else np.zeros((len(y), 0))
    Nw = np.asarray(new, float).reshape(n0, -1)[idx]
    cl = np.asarray(clusters)[idx]
    B = B[:, B.std(0) > 0] if B.shape[1] else B
    keep = Nw.std(0) > 0
    res = dict(n=int(len(y)), mean_err=float(y.mean()) if len(y) else None, k_new=int(keep.sum()))
    if len(y) < 50 or not keep.any() or (binary and (y.min() == y.max())):
        res.update(skipped="too few items, a constant outcome, or a constant new term", p=None, coef_sum=None, pass_=False)
        return res
    Nw = Nw[:, keep]
    X0 = _independent(np.hstack([np.ones((len(y), 1)), _std(B) if B.shape[1] else B]))
    X1 = _independent(np.hstack([X0, _std(Nw)]))
    if X1.shape[1] == X0.shape[1]:
        res.update(skipped="the new term is a linear function of the base covariates", p=None, coef_sum=None, pass_=False)
        return res
    b0, ll0, _ = _fitr(X0, y, binary)
    b1, ll1, cov1 = _fitr(X1, y, binary)
    k = Nw.shape[1]
    p = float(_st.chi2.sf(max(2 * (ll1 - ll0), 0), k))
    coefs = b1[-k:]
    ucl, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ucl))]
    boots = []
    for _ in range(n_boot):
        ii = np.concatenate([members[g] for g in rng.integers(0, len(ucl), len(ucl))])
        try:
            boots.append(float(_fitr(X1[ii], y[ii], binary)[0][-k:].sum()))
        except Exception:  # noqa: BLE001
            pass
    ci = [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))] if boots else [None, None]
    # out of sample: clusters split in half
    half = np.isin(inv, rng.permutation(len(ucl))[: len(ucl) // 2])
    oos = None
    if half.sum() > 20 and (~half).sum() > 20 and (not binary or (0 < y[half].mean() < 1 and 0 < y[~half].mean() < 1)):
        f0 = _fitr(X0[half], y[half], binary)[0]
        f1 = _fitr(X1[half], y[half], binary)[0]
        if binary:
            oos = dict(auroc_base=auroc(X0[~half] @ f0, y[~half]), auroc_full=auroc(X1[~half] @ f1, y[~half]))
        else:
            r0 = y[~half] - X0[~half] @ f0
            r1 = y[~half] - X1[~half] @ f1
            v = float(np.var(y[~half])) or 1e-12
            oos = dict(r2_base=1 - float(np.mean(r0 ** 2)) / v, r2_full=1 - float(np.mean(r1 ** 2)) / v)
    s = float(coefs.sum())
    ok_sign = (s * sign) > 0
    ci_ok = ci[0] is not None and ((ci[1] < 0) if sign < 0 else (ci[0] > 0))
    res.update(p=p, coefs=list(map(float, coefs)), coef_sum=s, ci95_sum=ci, oos=oos, n_clusters=int(len(ucl)),
               pass_=bool(p < 0.01 and ok_sign and ci_ok), predicted_sign=sign)
    return res


def _fitr(X, y, binary, l2=0.1):
    """Logistic fit by L-BFGS with a light ridge on the slopes (not the intercept): rare controls would otherwise
    separate the data and send coefficients to infinity, and plain Newton steps can overshoot when errors are rare.
    Returns (coefficients, unpenalised log-likelihood, None)."""
    if not binary:
        return _ols_fit(X, y)
    from scipy.optimize import minimize
    pen = np.r_[0.0, np.full(X.shape[1] - 1, l2)]

    def f(b):
        eta = X @ b
        ll = float(np.sum(y * eta - np.logaddexp(0, eta)))
        g = X.T @ (y - 1 / (1 + np.exp(-np.clip(eta, -30, 30))))
        return -ll + 0.5 * float(np.sum(pen * b * b)), -g + pen * b

    b0 = np.zeros(X.shape[1])
    ybar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    b0[0] = np.log(ybar / (1 - ybar))
    r = minimize(f, b0, jac=True, method="L-BFGS-B", options=dict(maxiter=500, gtol=1e-8))
    eta = X @ r.x
    return r.x, float(np.sum(y * eta - np.logaddexp(0, eta))), None


def _independent(X, tol=1e-8):
    """Drops columns that are (numerically) linear combinations of earlier ones, keeping the order. Full sets of one-hot
    controls next to an intercept, or a coarse count that is a function of a finer one, would otherwise make the fit
    singular."""
    keep, Q = [], np.zeros((X.shape[0], 0))
    for j in range(X.shape[1]):
        v = X[:, j] - Q @ (Q.T @ X[:, j]) if Q.shape[1] else X[:, j].copy()
        nv = np.linalg.norm(v)
        if nv > tol * max(np.linalg.norm(X[:, j]), 1e-12) and nv > 1e-10:
            Q = np.hstack([Q, (v / nv)[:, None]])
            keep.append(j)
    return X[:, keep]


def _seed_verdict(fits, need=2):
    ok = [bool(f.get("pass_")) for f in fits]
    return dict(seeds_passing=int(sum(ok)), seeds=len(ok), pass_=sum(ok) >= min(need, len(ok)) if ok else None)


def _base_covariates(T, counts):
    return np.hstack([np.asarray(T["ctrlm"], float), np.log1p(np.asarray(counts, float))])


# ------------------------------------------------------------------------------------------- T-diversity (all domains)
def diversity_features(train_pat, test_pat):
    """d2 = number of distinct G1 patterns in training that share the test item's G2 pattern; d3 the same one level up."""
    out = []
    for fine, coarse in ((0, 1), (1, 2)):
        pairs = np.unique(np.stack([train_pat[:, coarse], train_pat[:, fine]], 1), axis=0)
        u, c = np.unique(pairs[:, 0], return_counts=True)
        i = np.searchsorted(u, test_pat[:, coarse])
        i[i >= len(u)] = 0
        out.append(np.where(u[i] == test_pat[:, coarse], c[i], 0))
    return np.stack(out, 1)


def t_diversity(ctx, DS, EV, sizes, vsize):
    c = ctx.cfg
    D = DOMAINS[DS.domain]
    t = DS.primary_ood
    T = DS.tests[t]
    tp = np.asarray(T["pat"])
    sweep, verdict = [], []
    for size in sizes:
        tr = np.asarray(DS.pool["pat"])[np.sort(subset_idx(D, DS, size))]
        tabs = [np.unique(tr[:, k], return_counts=True) for k in range(3)]
        cnt = _lookup(tabs, tp)
        div = diversity_features(tr, tp)
        elig = (cnt[:, 0] == 0) & (cnt[:, 1] > 0)    # the answer has to come from a coarser level
        for seed in c["seeds"]["S"]:
            y = _y(EV[("S", size, seed)][t], DS.binary)
            f = added_value(y[elig], _base_covariates(T, cnt)[elig], np.log1p(div[elig]), np.asarray(T["block"])[elig],
                            DS.binary, n_boot=c["candidates"]["n_boot"] if size == vsize else 10, seed=seed)
            # the reverse question: do raw counts add anything once diversity is known? (Law C says: little)
            g = added_value(y[elig], np.hstack([np.asarray(T["ctrlm"], float), np.log1p(div)])[elig],
                            np.log1p(cnt[:, 1:])[elig], np.asarray(T["block"])[elig], DS.binary, n_boot=0, seed=seed)
            row = dict(size=size, seed=seed, eligible=int(elig.sum()), p=f.get("p"), coef_sum=f.get("coef_sum"),
                       ci95=f.get("ci95_sum"), pass_=f.get("pass_"), oos=f.get("oos"), counts_given_diversity_p=g.get("p"),
                       counts_given_diversity_coef=g.get("coef_sum"), skipped=f.get("skipped"))
            sweep.append(row)
            if size == vsize:
                verdict.append(f)
    v = _seed_verdict(verdict)
    v.update(test=t, size=vsize, eligible=int(sweep[[r["size"] for r in sweep].index(vsize)]["eligible"]) if sweep else 0,
             testable=bool(verdict) and all(not f.get("skipped") for f in verdict) and
             verdict[0]["n"] >= c["candidates"]["min_items"])
    if not v["testable"]:
        v["pass_"] = None
    v["sweep"] = sweep
    v["fits"] = verdict
    return v


# ------------------------------------------------------------------------------------------- T-orbit (chess)
def t_orbit(ctx, DS, EV, sizes, vsize):
    """Data-only part: collisions under each board map, predicted from half of the games (unbiased rarefaction on the
    union of the two patterns) and counted on the other half; per piece type, the share of seen patterns whose image is
    also seen, and outcome agreement on every collision. Model part: test items never seen exactly (G1 count 0); does
    the count of their mirror image in training lower the error? A placebo map (a fixed random pairing of patterns of
    the same piece type) must show nothing."""
    c = ctx.cfg["candidates"]
    D = DOMAINS["chess"]
    maps = tuple(SQ_MAPS)
    big = max(sizes)
    idx_all = subset_idx(D, DS, big)
    P = chess_pool_keys(DS, idx_all, maps)
    rank = P["rank"]
    nb = int(rank.max()) + 1
    out = dict(blocks=nb, items=int(len(rank)), maps={})
    # ---- collision law, half A predicts half B
    rng = np.random.default_rng(0)
    perm = rng.permutation(nb)
    inA = np.zeros(nb, bool)
    inA[perm[: nb // 2]] = True
    A_items = inA[rank]
    nA, nB = int(inA.sum()), int(nb - inA.sum())
    grid = sorted({int(x) for x in np.unique(np.geomspace(1, max(nB, 1), 14).astype(int))})
    test_keys = chess_raw_keys(DS.tests["test_rand"]["S"], DS.tests["test_rand"]["A"])[1]
    for m in maps:
        x, gx = P["key"], P["key_" + m]
        # unordered pairs {x, gx}, x != gx, over every key ever seen in the pool
        ux = np.unique(x)
        uimg = np.unique(gx)
        allk = np.union1d(ux, uimg)
        # mapped key for every key in allk (keys are exact, so the map is computed by decoding fields)
        img = _map_keyspace(allk, m)
        pair_lo = np.minimum(allk, img)
        pair_hi = np.maximum(allk, img)
        nontriv = pair_lo != pair_hi
        pairs = np.unique(np.stack([pair_lo[nontriv], pair_hi[nontriv]], 1), axis=0)
        # blocks per key in half A, and blocks containing either member of a pair in half A
        kb = np.unique(np.stack([x[A_items], rank[A_items]], 1), axis=0)
        k_lo = _count_lookup(kb[:, 0], pairs[:, 0])
        k_hi = _count_lookup(kb[:, 0], pairs[:, 1])
        both = _pair_blocks(kb, pairs)
        k_union = k_lo + k_hi - both
        rowsB = []
        # observed in half B: random subsets of m blocks, several draws
        Bblocks = np.flatnonzero(~inA)
        xB, rB = x[~A_items], rank[~A_items]
        for mm in grid:
            pred = float(np.sum(1 - noncoverage_unbiased(k_lo, nA, mm) - noncoverage_unbiased(k_hi, nA, mm)
                                + noncoverage_unbiased(k_union, nA, mm))) if mm <= nA else None
            obs = []
            for d in range(c["collision_draws"]):
                pick = np.zeros(nb, bool)
                pick[rng.choice(Bblocks, mm, replace=False)] = True
                seen = np.unique(xB[pick[rB]])
                obs.append(int((np.isin(pairs[:, 0], seen) & np.isin(pairs[:, 1], seen)).sum()))
            rowsB.append(dict(blocks=mm, predicted=pred, observed=float(np.mean(obs)), observed_sd=float(np.std(obs))))
        # pre-registered: judged where at least 20 collisions are predicted (below that, a handful of draws is pure noise)
        ok = [abs(r["observed"] - r["predicted"]) / r["predicted"] for r in rowsB
              if r["predicted"] is not None and r["predicted"] >= 20]
        law = dict(rows=rowsB, max_rel_err=float(max(ok)) if ok else None,
                   pass_=bool(ok) and max(ok) <= c["collision_tol"])
        # ---- per piece type: support closure and outcome agreement over the whole pool
        first = {}
        per_piece = {}
        seen_keys = ux
        img_seen = np.isin(_map_keyspace(seen_keys, m), seen_keys)
        pt_of = _pt_of_key(seen_keys)
        for p_ in np.unique(pt_of):
            mk = pt_of == p_
            per_piece[int(p_)] = dict(patterns=int(mk.sum()), image_seen=float(img_seen[mk].mean()))
        # outcome agreement: a collision pair agrees if some outcome of x, mapped, equals some outcome of g(x)
        coll = np.isin(x, seen_keys[img_seen])
        agree_item = _pair_in(gx[coll], P["desc_" + m][coll], x, P["desc"])
        kk = x[coll]
        uk, inv = np.unique(kk, return_inverse=True)
        agree_key = np.zeros(len(uk), bool)
        np.logical_or.at(agree_key, inv, agree_item)
        pt_k = _pt_of_key(uk)
        for p_ in per_piece:
            mk = pt_k == p_
            per_piece[p_]["collisions"] = int(mk.sum())
            per_piece[p_]["agreement"] = float(agree_key[mk].mean()) if mk.any() else None
        # ---- detection time vs coverage time (blocks in pool order)
        fr = _first_rank(x, rank)
        det, cov50 = None, None
        tk_first = _lookup_first(fr, test_keys)
        for mm in sorted(set(grid + [nb])):
            s_ = fr[0][fr[1] < mm]
            ins = np.isin(s_, _map_keyspace(s_, m))
            n_coll = int(ins.sum()) // 2
            if det is None and n_coll >= c["detect_collisions"]:
                det = mm
            if cov50 is None and np.mean(tk_first < mm) >= 0.5:
                cov50 = mm
        out["maps"][m] = dict(collision_law=law, per_piece=per_piece, overall_image_seen=float(img_seen.mean()),
                              overall_agreement=float(agree_key.mean()) if len(agree_key) else None,
                              blocks_to_detect=det, blocks_to_cover_half_test=cov50)
    # ---- model part: orbit witnesses of unseen test items, against a placebo pairing
    t = "test_rand"
    T = DS.tests[t]
    F, tk = chess_raw_keys(T["S"], T["A"])
    sweep, verdict, placebo_v = [], [], []
    for size in sizes:
        idx = subset_idx(D, DS, size)
        trk = P["key"][rank < _blocks_in(DS, idx)] if size != big else P["key"]
        tabs = _count_tables(DS, idx)
        cnt = _lookup(tabs, np.asarray(T["pat"]))
        g1 = _count_lookup(trk, tk)
        w_true = _count_lookup(trk, map_keys(F, SYM_TRUE))
        w_plac = _count_lookup(trk, _placebo_keys(tk, trk))
        elig = g1 == 0
        for seed in ctx.cfg["seeds"]["S"]:
            y = _y(EV[("S", size, seed)][t], DS.binary)
            base = _base_covariates(T, cnt)[elig]
            nbt = c["n_boot"] if size == vsize else 10
            f = added_value(y[elig], base, np.log1p(w_true[elig]), np.asarray(T["block"])[elig], True, n_boot=nbt, seed=seed)
            g = added_value(y[elig], base, np.log1p(w_plac[elig]), np.asarray(T["block"])[elig], True, n_boot=nbt, seed=seed)
            sweep.append(dict(size=size, seed=seed, eligible=int(elig.sum()), with_mirror_witness=int((w_true[elig] > 0).sum()),
                              true_p=f.get("p"), true_coef=f.get("coef_sum"), true_ci=f.get("ci95_sum"), true_pass=f.get("pass_"),
                              placebo_p=g.get("p"), placebo_coef=g.get("coef_sum"), placebo_ci=g.get("ci95_sum"),
                              placebo_pass=g.get("pass_"), err_with_mirror=float(y[elig & (w_true > 0)].mean()) if (elig & (w_true > 0)).any() else None,
                              err_without_mirror=float(y[elig & (w_true == 0)].mean()) if (elig & (w_true == 0)).any() else None))
            if size == vsize:
                verdict.append(f)
                placebo_v.append(g)
    v = _seed_verdict(verdict)
    pv = _seed_verdict(placebo_v)
    v["placebo_seeds_passing"] = pv["seeds_passing"]
    v["testable"] = bool(verdict) and all(not f.get("skipped") for f in verdict) and verdict[0]["n"] >= c["min_items"]
    v["pass_"] = (bool(v["pass_"]) and not pv["pass_"]) if v["testable"] else None
    law_ok = out["maps"][SYM_TRUE]["collision_law"]["pass_"]
    det = out["maps"][SYM_TRUE]
    out.update(model=dict(v, sweep=sweep, fits=verdict, placebo_fits=placebo_v), collision_law_pass=law_ok,
               detect_before_cover=(det["blocks_to_detect"] is not None and (det["blocks_to_cover_half_test"] is None or
                                                                             det["blocks_to_detect"] < det["blocks_to_cover_half_test"])))
    out["pass_"] = v["pass_"]
    return out


def _blocks_in(DS, idx):
    return int(np.asarray(DS.pool["rank"])[np.asarray(idx)].max()) + 1 if len(idx) else 0


def _decode(keys):
    k = np.asarray(keys, np.int64)
    cas = k % 2; k = k // 2
    ep = k % 2; k = k // 2
    cap = k % 2; k = k // 2
    promo = k % 8; k = k // 8
    ts = k % 64; k = k // 64
    fs = k % 65; pt = k // 65
    return dict(pt=pt, fs=fs, ts=ts, promo=promo, cap=cap, ep=ep, cas=cas)


def _map_keyspace(keys, name):
    return map_keys(_decode(keys), name)


def _pt_of_key(keys):
    return _decode(keys)["pt"]


def _pair_blocks(kb, pairs):
    """Number of half-A blocks that contain BOTH members of each pair (vectorised join on (pair, block))."""
    if len(pairs) == 0 or len(kb) == 0:
        return np.zeros(len(pairs), np.int64)
    pid = np.arange(len(pairs))
    o_lo, o_hi = np.argsort(pairs[:, 0]), np.argsort(pairs[:, 1])
    lo_sorted, hi_sorted = pairs[o_lo, 0], pairs[o_hi, 1]

    def members(sorted_keys, order):
        i = np.searchsorted(sorted_keys, kb[:, 0])
        i[i >= len(sorted_keys)] = 0
        hit = sorted_keys[i] == kb[:, 0]
        return pid[order[i[hit]]], kb[hit, 1]

    p_lo, b_lo = members(lo_sorted, o_lo)
    p_hi, b_hi = members(hi_sorted, o_hi)
    both = _pair_in(p_lo, b_lo, p_hi, b_hi)
    return np.bincount(p_lo[both], minlength=len(pairs)).astype(np.int64)


def _first_rank(keys, rank):
    order = np.lexsort((rank, keys))
    k, r = keys[order], rank[order]
    first = np.r_[True, k[1:] != k[:-1]]
    return k[first], r[first]


def _lookup_first(fr, q):
    u, r = fr
    i = np.searchsorted(u, q)
    i[i >= len(u)] = 0
    return np.where(u[i] == q, r[i], np.iinfo(np.int64).max)


def _placebo_keys(test_keys, train_keys):
    """A fixed random pairing among the training keys of the same piece type: same count distribution as a real orbit
    witness, no symmetry behind it. Test keys absent from training are paired with a random training key of their type."""
    rng = np.random.default_rng(31)
    u = np.unique(train_keys)
    pt = _pt_of_key(u)
    pt_t = _pt_of_key(test_keys)
    out = np.empty(len(test_keys), np.int64)
    h = (test_keys * np.int64(0x9E3779B1)) & np.int64(0x7FFFFFFF)
    for p_ in np.unique(pt_t):
        pool = u[pt == p_]
        m = pt_t == p_
        if len(pool) == 0:
            out[m] = -1
            continue
        shuf = rng.permutation(pool)
        out[m] = shuf[h[m] % len(shuf)]
    return out


# ------------------------------------------------------------------------------------------- T-closure (chess)
SLIDERS = (3, 4, 5)   # bishop, rook, queen: composing two collinear moves gives a move. Pawn, knight, king: it does not.


def _disp(F):
    fs = np.where(F["fs"] == 64, F["ts"], F["fs"])
    return F["ts"] % 8 - fs % 8, F["ts"] // 8 - fs // 8


def closure_depth(train_F, test_F, max_depth=7):
    """Generative closure of candidate 1 on exact witnesses. A test move fs -> ts of piece p along a straight line is
    derivable at depth L if the squares of that line can be crossed by L witnessed moves of the same piece, each of
    them an exact training move (from-square, to-square) in the same direction: fs -> s_a -> s_b -> ... -> ts.
    1 = the exact move (any flags) was witnessed; 0 = not derivable. Computed for every piece; composition is a valid
    rule only for sliders (bishop, rook, queen), so the other pieces act as a built-in placebo."""
    ok = (train_F["cas"] == 0) & (train_F["fs"] != 64)
    edges = set(((train_F["pt"][ok] * 64 + train_F["fs"][ok]) * 64 + train_F["ts"][ok]).tolist())
    fs_all, ts_all, pt_all = test_F["fs"], test_F["ts"], test_F["pt"]
    out = np.zeros(len(ts_all), np.int64)
    for i in range(len(ts_all)):
        fs, ts, p_ = int(fs_all[i]), int(ts_all[i]), int(pt_all[i])
        if fs == 64 or test_F["cas"][i]:
            continue
        dx, dy = ts % 8 - fs % 8, ts // 8 - fs // 8
        k = max(abs(dx), abs(dy))
        if k == 0 or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
            continue
        ux, uy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        ray = [fs + j * (uy * 8 + ux) for j in range(k + 1)]
        base = p_ * 4096
        dist = [0] + [10 ** 6] * k
        for j in range(1, k + 1):
            for i0 in range(j):
                if dist[i0] < 10 ** 6 and (base + ray[i0] * 64 + ray[j]) in edges:
                    dist[j] = min(dist[j], dist[i0] + 1)
        out[i] = dist[k] if dist[k] <= max_depth else 0
    return out


def t_closure(ctx, DS, EV, sizes, vsize):
    c = ctx.cfg["candidates"]
    D = DOMAINS["chess"]
    t = "test_rand"
    T = DS.tests[t]
    TF, tk = chess_raw_keys(T["S"], T["A"])
    sweep, by_size = [], {}
    for size in sizes:
        idx = np.sort(subset_idx(D, DS, size))
        trF_parts, trk_parts = [], []
        for j in _pool_slices(DS, idx):
            F, k = chess_raw_keys(DS.pool["S"][j], DS.pool["A"][j])
            trF_parts.append(F)
            trk_parts.append(k)
        trF = {k: np.concatenate([p[k] for p in trF_parts]) for k in trF_parts[0]}
        cnt = _lookup(_count_tables(DS, idx), np.asarray(T["pat"]))
        depth = closure_depth(trF, TF)
        # eligible: the exact move was never witnessed (depth != 1, G1 count 0), and it is a straight-line move of at
        # least two squares (only then can two witnessed moves compose into it)
        straight_len = np.maximum(np.abs(_disp(TF)[0]), np.abs(_disp(TF)[1]))
        dxy = _disp(TF)
        straight = (dxy[0] == 0) | (dxy[1] == 0) | (np.abs(dxy[0]) == np.abs(dxy[1]))
        elig_all = (depth != 1) & (cnt[:, 0] == 0) & straight & (straight_len >= 2) & (TF["cas"] == 0) & (TF["fs"] != 64)
        z = np.where(depth > 0, 1.0 / np.maximum(depth, 1), 0.0)
        for group, gm in (("sliders", np.isin(TF["pt"], SLIDERS)), ("non_sliders", ~np.isin(TF["pt"], SLIDERS))):
            elig = elig_all & gm
            for seed in ctx.cfg["seeds"]["S"]:
                y = _y(EV[("S", size, seed)][t], True)
                f = added_value(y[elig], _base_covariates(T, cnt)[elig], z[elig], np.asarray(T["block"])[elig], True,
                                n_boot=c["n_boot"] if size == min(sizes) else 10, seed=seed)
                sweep.append(dict(size=size, seed=seed, group=group, eligible=int(elig.sum()), derivable=int((depth[elig] > 0).sum()),
                                  err_derivable=float(y[elig & (depth > 0)].mean()) if (elig & (depth > 0)).any() else None,
                                  err_not=float(y[elig & (depth == 0)].mean()) if (elig & (depth == 0)).any() else None,
                                  p=f.get("p"), coef=f.get("coef_sum"), ci95=f.get("ci95_sum"), pass_=f.get("pass_"),
                                  skipped=f.get("skipped")))
                by_size.setdefault((size, group), []).append(f)
        by_size[(size, "closure_coverage")] = dict(plain=float((cnt[:, 1] > 0).mean()),
                                                   with_closure=float(((cnt[:, 1] > 0) | (depth > 0)).mean()))
    vs = min(sizes)   # pre-registered: the smallest data size, where most displacements are still unwitnessed
    fits = by_size[(vs, "sliders")]
    v = _seed_verdict(fits)
    v["testable"] = all(not f.get("skipped") for f in fits) and fits[0]["n"] >= c["min_items"]
    if not v["testable"]:
        v["pass_"] = None
    nf = by_size[(vs, "non_sliders")]
    v.update(size=vs, test=t, non_slider=_seed_verdict(nf), sweep=sweep,
             closure_coverage={str(s): by_size[(s, "closure_coverage")] for s in sizes}, fits=fits)
    return v


# ------------------------------------------------------------------------------------------- T-holonomy (chess)
def board_from_state(s, system):
    VB = chess.variant.find_variant(_PGN_VARIANT_NAME[system]) if system not in ("standard", "chess960") else chess.Board
    b = VB(chess960=(system == "chess960"))
    b.clear_board()
    for sq in range(64):
        v = int(s[sq])
        if v:
            b.set_piece_at(sq, chess.Piece((v - 1) % 6 + 1, chess.WHITE if v <= 6 else chess.BLACK))
    b.turn = chess.WHITE if s[64] == 1 else chess.BLACK
    cr = 0
    for bit, sq in ((65, chess.H1), (66, chess.A1), (67, chess.H8), (68, chess.A8)):
        if s[bit]:
            cr |= chess.BB_SQUARES[sq]
    b.castling_rights = cr
    b.castling_rights = b.clean_castling_rights()
    if s[69]:
        b.ep_square = chess.square(int(s[69]) - 1, 5 if b.turn == chess.WHITE else 2)
    if hasattr(b, "pockets"):
        for i, pt in enumerate((chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)):
            for _ in range(int(s[70 + i])):
                b.pockets[chess.WHITE].add(pt)
            for _ in range(int(s[75 + i])):
                b.pockets[chess.BLACK].add(pt)
    if hasattr(b, "remaining_checks"):
        b.remaining_checks[chess.WHITE] = int(s[80])
        b.remaining_checks[chess.BLACK] = int(s[81])
    return b


def _move_of(a):
    if a[0] == 64:
        return chess.Move(int(a[1]), int(a[1]), drop=int(a[2]))
    return chess.Move(int(a[0]), int(a[1]), promotion=int(a[2]) or None)


def _snapshot(b):
    p = getattr(b, "pockets", None)
    return b.board_fen() + ("" if p is None else str(p[0]) + "/" + str(p[1]))


def _commutes(b, a, m):
    try:
        x = b.copy(stack=False)
        x.push(a)
        if x.is_variant_end():
            return False
        x.push(chess.Move.null())
        if not x.is_legal(m):
            return False
        x.push(m)
        y = b.copy(stack=False)
        y.push(m)
        if y.is_variant_end():
            return False
        y.push(chess.Move.null())
        if not y.is_legal(a):
            return False
        y.push(a)
        return _snapshot(x) == _snapshot(y)
    except Exception:  # noqa: BLE001
        return False


def holonomy_chunk(args):
    """Worker: curvature of each item = share of other legal moves of the mover that do not commute with the logged move
    (played in either order, with a pass in between). NaN when the state cannot be rebuilt or the move is not legal."""
    S, A, system, k, seed = args
    rng = random.Random(seed)
    out = np.full(len(S), np.nan, np.float32)
    for i in range(len(S)):
        try:
            b = board_from_state(S[i], system)
            a = _move_of(A[i])
            if not b.is_legal(a):
                continue
            others = [m for m in b.legal_moves if m != a]
            if not others:
                continue
            pick = rng.sample(others, min(k, len(others)))
            out[i] = 1.0 - sum(_commutes(b, a, m) for m in pick) / len(pick)
        except Exception:  # noqa: BLE001
            continue
    return out


def holonomy_items(ctx, S, A, system):
    import multiprocessing as mp
    c = ctx.cfg["candidates"]
    S = np.asarray(S)
    A = np.asarray(A)
    chunks = [(S[i:i + 500], A[i:i + 500], system, c["holonomy_pairs"], i) for i in range(0, len(S), 500)]
    if ctx.workers > 1:
        with mp.get_context("fork").Pool(ctx.workers) as pool:
            parts = pool.map(holonomy_chunk, chunks)
    else:
        parts = [holonomy_chunk(x) for x in chunks]
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def t_holonomy(ctx, DS, EV, sizes, vsize):
    c = ctx.cfg["candidates"]
    D = DOMAINS["chess"]
    t = "test_rand"
    T = DS.tests[t]
    t0 = time.time()
    kappa = holonomy_items(ctx, T["S"], T["A"], DS.system)
    ok = np.isfinite(kappa)
    sweep, fits = [], []
    for size in sizes:
        cnt = _lookup(_count_tables(DS, subset_idx(D, DS, size)), np.asarray(T["pat"]))
        for seed in ctx.cfg["seeds"]["S"]:
            y = _y(EV[("S", size, seed)][t], True)
            f = added_value(y[ok], _base_covariates(T, cnt)[ok], kappa[ok], np.asarray(T["block"])[ok], True,
                            n_boot=c["n_boot"] if size == vsize else 10, seed=seed, sign=+1)
            q = np.quantile(kappa[ok], [0.5]) if ok.any() else [0]
            sweep.append(dict(size=size, seed=seed, n=int(ok.sum()), p=f.get("p"), coef=f.get("coef_sum"), ci95=f.get("ci95_sum"),
                              pass_=f.get("pass_"), err_flat=float(y[ok & (kappa == 0)].mean()) if (ok & (kappa == 0)).any() else None,
                              err_curved=float(y[ok & (kappa > q[0])].mean()) if (ok & (kappa > q[0])).any() else None))
            if size == vsize:
                fits.append(f)
    v = _seed_verdict(fits)
    v["testable"] = bool(fits) and all(not f.get("skipped") for f in fits) and fits[0]["n"] >= c["min_items"]
    if not v["testable"]:
        v["pass_"] = None
    v.update(test=t, size=vsize, items=int(len(kappa)), rebuilt=int(ok.sum()), seconds=time.time() - t0,
             kappa_mean=float(np.nanmean(kappa)) if ok.any() else None,
             kappa_share_zero=float(np.mean(kappa[ok] == 0)) if ok.any() else None, sweep=sweep, fits=fits)
    return v


# ------------------------------------------------------------------------------------------- T-popper (all domains)
def popper_predict(train_pat, train_out, test_pat, levels=(0, 1, 2)):
    """The falsification learner (no gradients). For each test item: if its exact pattern (G1) was seen, return the
    outcome seen there most often. Otherwise go to the finest coarser level whose rule cell is alive: a cell (pattern at
    level G) is alive if all of its distinct finer sub-patterns agree on the outcome (one disagreeing sub-pattern kills
    it). Confidence follows Law C: the number of distinct agreeing sub-patterns. Returns (prediction, level used, d)."""
    n = len(test_pat)
    pred = np.full(n, -1, np.int64)
    lvl = np.full(n, -1, np.int64)
    dcnt = np.zeros(n, np.int64)
    # level 0: memorised outcome (mode)
    pairs, pc = np.unique(np.stack([train_pat[:, 0], train_out], 1), axis=0, return_counts=True)
    order = np.lexsort((-pc, pairs[:, 0]))
    pairs = pairs[order]
    first = np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]
    u0, o0 = pairs[first, 0], pairs[first, 1]
    i = np.searchsorted(u0, test_pat[:, 0]); i[i >= len(u0)] = 0
    hit = u0[i] == test_pat[:, 0]
    pred[hit], lvl[hit] = o0[i[hit]], 0
    for L in levels[1:]:
        # sub-pattern = the pattern one level finer; distinct (sub-pattern, outcome) pairs per cell
        fine = L - 1
        tri = np.unique(np.stack([train_pat[:, L], train_pat[:, fine], train_out], 1), axis=0)
        cell, sub, out = tri[:, 0], tri[:, 1], tri[:, 2]
        uc, start, cnt = np.unique(cell, return_index=True, return_counts=True)
        alive = np.zeros(len(uc), bool)
        rule = np.zeros(len(uc), np.int64)
        d = np.zeros(len(uc), np.int64)
        # alive iff one outcome only across all sub-patterns
        nout = np.add.reduceat(np.r_[1, (out[1:] != out[:-1]) | (cell[1:] != cell[:-1])].astype(np.int64), start)
        alive = nout == 1
        rule = out[start]
        d = np.array([len(np.unique(sub[s:s + k])) for s, k in zip(start, cnt)], np.int64)
        need = pred < 0
        j = np.searchsorted(uc, test_pat[:, L]); j[j >= len(uc)] = 0
        h = need & (uc[j] == test_pat[:, L]) & alive[j]
        pred[h], lvl[h], dcnt[h] = rule[j[h]], L, d[j[h]]
    return pred, lvl, dcnt


def chess_outcome_class(DS, d):
    """Outcome label of a chess item for the Popper learner: the board change in the mover's frame, relative to the
    move's target square (so that one rule cell can cover translated patterns)."""
    S, S2, A = np.asarray(d["S"]), np.asarray(d["S2"]), np.asarray(d["A"])
    white = S[:, 64] == 1
    ts = np.where(white, A[:, 1], A[:, 1] ^ 56).astype(np.int64)
    diff = S[:, :64] != S2[:, :64]
    rows, cols = np.nonzero(diff)
    code = S2[rows, cols].astype(np.int64)
    w = white[rows]
    sqn = np.where(w, cols, cols ^ 56)
    coden = np.where(w | (code == 0), code, np.where(code <= 6, code + 6, code - 6))
    rel = (sqn // 8 - ts[rows] // 8 + 8) * 17 + (sqn % 8 - ts[rows] % 8 + 8)
    T = np.random.default_rng(77).integers(1, 2 ** 62, (17 * 17, 16), dtype=np.int64).astype(np.uint64)
    h = np.zeros(len(S), np.uint64)
    np.add.at(h, rows, T[rel, coden])
    # extra tokens (turn, castling rights, en-passant file, pockets, checks) enter as their CHANGE, so that "this move
    # removes the castling right it touches" is one outcome whatever the rights were before
    dm = S2[:, 64:].astype(np.int64) - S[:, 64:].astype(np.int64)
    # mover's frame: for Black, the colour-specific tokens swap places and the turn change is mirrored
    perm = np.r_[0, 3, 4, 1, 2, 5, np.arange(11, 16), np.arange(6, 11), 17, 16]
    dm = np.where(white[:, None], dm, dm[:, perm])
    dm[:, 0] = np.where(white, dm[:, 0], -dm[:, 0])
    dm[:, 5] = S2[:, 69]          # the en-passant file is set by the move itself, whatever it was before: absolute
    dmeta = (dm % 16).astype(np.uint64)
    meta = (dmeta * (np.uint64(16) ** np.arange(18, dtype=np.uint64))).sum(1)
    return (h ^ (meta * np.uint64(0x9E3779B97F4A7C15))).view(np.int64)


def apply_chess_outcome(DS, d, pred_class, train_examples):
    """Turns a predicted outcome class into a predicted next state, by replaying one training example of that class
    on the test item (relative to its target square). Returns a boolean 'exactly right' per item."""
    S, S2, A = np.asarray(d["S"]), np.asarray(d["S2"]), np.asarray(d["A"])
    true_cls = chess_outcome_class(DS, d)
    # an outcome class fixes the board change relative to the target square, so the predicted state is right iff the
    # class is the true class (classes are exact set-hashes of the relative change and the new extra tokens)
    return (pred_class == true_cls) & (pred_class != -1)


def popper_outcomes(DS, d):
    if DS.domain == "chess":
        return chess_outcome_class(DS, d)
    if DS.domain == "chem":
        return np.asarray(d["tgt_hash"]) if "tgt_hash" in d else None
    return None


def t_popper(ctx, DS, EV, sizes, vsize):
    """The falsification learner against the trained transformer / LSTM, on the same training subsets and test items.
    Chess: exact next state. Science domains with continuous targets are not testable by this learner (it predicts
    classes), and are reported as such."""
    c = ctx.cfg["candidates"]
    D = DOMAINS[DS.domain]
    if DS.domain != "chess":
        return dict(pass_=None, testable=False, reason="the falsification learner predicts discrete outcomes; "
                    "this domain's target is continuous (rivers, air) or a sequence (chemistry)")
    rows, verdict = [], None
    tcls = {t: chess_outcome_class(DS, DS.tests[t]) for t in DS.tests}
    for size in sizes:   # the training outcomes are computed once per size and shared by both test sets
        idx = np.sort(subset_idx(D, DS, size))
        pcls, ppat = [], []
        for j in _pool_slices(DS, idx):
            sl = {k: DS.pool[k][j] for k in ("S", "S2", "A")}
            pcls.append(chess_outcome_class(DS, sl))
            ppat.append(np.asarray(DS.pool["pat"][j]))
        pcls, ppat = np.concatenate(pcls), np.concatenate(ppat)
        for t in DS.tests:
            T = DS.tests[t]
            pred, lvl, dd = popper_predict(ppat, pcls, np.asarray(T["pat"]))
            right = (pred == tcls[t]) & (pred != -1)
            err_p = 1 - right.astype(float)
            errs_m = [float(np.mean(EV[("S", size, s)][t]["bin"])) for s in ctx.cfg["seeds"]["S"]]
            bm = np.mean([EV[("S", size, s)][t]["bin"] for s in ctx.cfg["seeds"]["S"]], 0)
            diff = effect_with_ci(bm, err_p, np.asarray(T["block"]), np.asarray(T["block"]), n_boot=c["n_boot"], ratio=False)
            rows.append(dict(test=t, size=size, popper_err=float(err_p.mean()), model_err=float(np.mean(errs_m)),
                             model_err_sd=float(np.std(errs_m)), abstain=float((pred == -1).mean()),
                             level_share={f"G{L + 1}": float(np.mean(lvl == L)) for L in range(3)},
                             popper_err_by_level={f"G{L + 1}": float(err_p[lvl == L].mean()) for L in range(3) if (lvl == L).any()},
                             model_err_by_popper_level={f"G{L + 1}": float(bm[lvl == L].mean()) for L in range(3) if (lvl == L).any()},
                             diff_model_minus_popper=diff))
            if t == DS.primary_ood and size == min(sizes):
                verdict = rows[-1]
        del pcls, ppat
        trim_ram()
    # pre-registered: at the smallest data size, on the off-distribution test, the falsification learner's error is lower
    # than the trained model's (seed mean), with a cluster-bootstrap CI of the difference above 0
    d = verdict["diff_model_minus_popper"]
    p_ = bool(d.get("ci95") and d["ci95"][0] is not None and d["ci95"][0] > 0)
    return dict(pass_=p_, testable=True, verdict_cell=dict(test=DS.primary_ood, size=min(sizes)), rows=rows)


# ------------------------------------------------------------------------------------------- the unit and its report
def u_candidates(ctx, u):
    c = ctx.cfg
    dom, s = u.dom, u.sys
    DS = get_ds(ctx, dom, s)
    sizes = planned_sizes(c, dom, s)
    vsize = c[dom]["verdict_size"]
    EV = {("S", size, seed): load_eval(ctx, grid_name(dom, s, "S", size, seed)) for size in sizes for seed in c["seeds"]["S"]}
    out = dict(domain=dom, system=s, sizes=sizes, verdict_size=vsize, tests={})
    todo = ["diversity", "popper"] + (["orbit", "closure", "holonomy"] if dom == "chess" else [])
    for name in todo:
        t0 = time.time()
        log(f"  candidate test {name} on {dom}/{s}")
        try:
            r = globals()["t_" + name](ctx, DS, EV, sizes, vsize)
        except Exception as e:  # noqa: BLE001  one failed test must not hide the others; it is reported with its traceback
            r = dict(pass_=None, testable=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
            log(f"    {name} FAILED: {type(e).__name__}: {e}")
        r["seconds"] = time.time() - t0
        out["tests"][name] = r
        trim_ram()
    md = candidate_report_md(out)
    rel = f"reports/candidates/{dom}_{s}.md"
    atomic_write_bytes(ctx.store._lpath(rel), md.encode())
    ctx.store.put(rel)
    out["report"] = rel
    return out


def candidate_report_md(o):
    L = [f"# Candidate mechanisms on {o['domain']} / {o['system']}\n\n",
         md_table([dict(test=k, testable="yes" if v.get("testable", v.get("pass_") is not None) else "no", verdict=_mark(v.get("pass_")),
                        seeds=f"{v.get('seeds_passing', '-')}/{v.get('seeds', '-')}", note=(v.get("error") or v.get("reason") or "")[:120],
                        seconds=round(v.get("seconds", 0), 1)) for k, v in o["tests"].items()],
                  ["test", "testable", "verdict", "seeds", "note", "seconds"])]
    T = o["tests"]
    if "orbit" in T and "maps" in T["orbit"]:
        L.append("\n## Orbit collisions (candidate 3)\n\n")
        L.append(md_table([dict(map=m, collision_law_max_rel_err=_fmt(v["collision_law"]["max_rel_err"]),
                                law=_mark(v["collision_law"]["pass_"]), image_seen=_fmt(v["overall_image_seen"]),
                                agreement=_fmt(v["overall_agreement"]), blocks_to_detect=v["blocks_to_detect"],
                                blocks_to_cover_half=v["blocks_to_cover_half_test"]) for m, v in T["orbit"]["maps"].items()],
                          ["map", "collision_law_max_rel_err", "law", "image_seen", "agreement", "blocks_to_detect", "blocks_to_cover_half"]))
        L.append("\nPer piece type (share of seen patterns whose mapped image is also seen; outcome agreement on collisions):\n\n")
        L.append(md_table([dict(map=m, piece=p, patterns=d["patterns"], image_seen=_fmt(d["image_seen"]), agreement=_fmt(d.get("agreement")))
                           for m, v in T["orbit"]["maps"].items() for p, d in v["per_piece"].items()],
                          ["map", "piece", "patterns", "image_seen", "agreement"]))
        L.append("\nModel errors of never-seen test moves, mirror witness vs placebo:\n\n")
        L.append(md_table(T["orbit"]["model"]["sweep"], ["size", "seed", "eligible", "with_mirror_witness", "err_with_mirror",
                                                          "err_without_mirror", "true_coef", "true_p", "true_pass", "placebo_coef",
                                                          "placebo_p", "placebo_pass"]))
    for name, cols in (("closure", ["size", "seed", "group", "eligible", "derivable", "err_derivable", "err_not", "coef", "p", "pass_"]),
                       ("diversity", ["size", "seed", "eligible", "coef_sum", "p", "pass_", "counts_given_diversity_coef", "counts_given_diversity_p"]),
                       ("holonomy", ["size", "seed", "n", "err_flat", "err_curved", "coef", "p", "pass_"])):
        if name in T and T[name].get("sweep"):
            L.append(f"\n## {name}\n\n" + md_table(T[name]["sweep"], cols))
    if "popper" in T and T["popper"].get("rows"):
        L.append("\n## Falsification learner vs trained model\n\n")
        L.append(md_table([dict(test=r["test"], size=r["size"], popper_err=_fmt(r["popper_err"]), model_err=_fmt(r["model_err"]),
                                abstain=_fmt(r["abstain"]), diff=_fmt(r["diff_model_minus_popper"].get("est")),
                                ci=_fmt(r["diff_model_minus_popper"].get("ci95"))) for r in T["popper"]["rows"]],
                          ["test", "size", "popper_err", "model_err", "abstain", "diff", "ci"]))
    for k, v in T.items():
        if v.get("traceback"):
            L.append(f"\n## {k} failed\n\n```\n{v['traceback']}\n```\n")
    return "".join(L)


def build_candidate_board(ctx):
    c = ctx.cfg
    rows, dom_tally = [], {}
    for dom, s in systems_in_order(c):
        r = unit_result(ctx, f"cand/{dom}/{s}")
        row = dict(system=f"{dom}/{s}")
        for t in CAND_TESTS:
            v = (r or {}).get("tests", {}).get(t)
            row[t] = "pending" if r is None else ("-" if v is None else ("n/t" if v.get("pass_") is None else _mark(v["pass_"])))
            if v is not None and v.get("pass_") is not None:
                dom_tally.setdefault((dom, t), []).append(bool(v["pass_"]))
        cl = unit_result(ctx, f"closure/{dom}/{s}") if dom == "chess" else None
        row["closure_learner"] = "-" if dom != "chess" else ("pending" if cl is None else
                                                            f"W1 {_mark(cl['W1'])}, W2 {_mark(cl['W2'])}")
        if cl is not None:
            dom_tally.setdefault((dom, "closure_learner"), []).append(bool(cl["pass_"]))
        rows.append(row)
    agg = []
    for (dom, t), v in sorted(dom_tally.items()):
        need = c["analysis"]["chess_systems_needed"] if dom == "chess" else 1
        agg.append(dict(domain=dom, test=t, passing=f"{sum(v)}/{len(v)}", verdict="PASS" if sum(v) >= min(need, len(v)) else "FAIL"))
    md = ("# Candidate mechanisms: real-data scoreboard\n\n"
          f"Updated {time.strftime('%Y-%m-%d %H:%M')} by {ctx.host}. n/t = not testable on this system (reason in its report).\n\n"
          + md_table(rows, ["system"] + list(CAND_TESTS) + ["closure_learner"]) + "\n## Per domain\n\n" + (md_table(agg, ["domain", "test", "passing", "verdict"]) if agg else "_none yet_\n")
          + "\nChess counts a test as passed when it holds in at least " + str(c["analysis"]["chess_systems_needed"])
          + " of the testable systems; a science domain has one system. Reports: `reports/candidates/`.\n")
    atomic_write_bytes(ctx.store._lpath("reports/CANDIDATES.md"), md.encode())
    ctx.store.put("reports/CANDIDATES.md")
    return md


UNIT_FUNCS.update(cand=u_candidates)
