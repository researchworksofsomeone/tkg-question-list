# ======================================================================================================
# STATISTICS ENGINE: coverage (H1), witness regressions (H2, H2c), gap (H3), error detection (H9),
# curation (H7), deletion effects (H2b), multiple testing, and the failure diagnostics for each of them
# ======================================================================================================
from scipy import stats as _st

LEVELS = ("G1", "G2", "G3")
COUNT_BINS = (0, 1, 2, 4, 11, 101, 1001, 10 ** 12)
COUNT_BIN_NAMES = ("0", "1", "2-3", "4-10", "11-100", "101-1000", ">1000")


def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (n - i) * p[j]))
        adj[j] = run
    return adj


def witness_counts(train_pat, query_pat):
    """For each query pattern id, how many training items share it. Works on int64 arrays of any size."""
    u, c = np.unique(train_pat, return_counts=True)
    idx = np.searchsorted(u, query_pat)
    idx[idx >= len(u)] = 0
    hit = u[idx] == query_pat
    return np.where(hit, c[idx], 0).astype(np.int64)


def count_bin(c):
    return np.digitize(c, COUNT_BINS[1:-1], right=False)


# --------------------------------------------------------------------------------------------- H1 coverage
def noncoverage_unbiased(k, n, m):
    """Unbiased estimate of (1-q)^m from k blocks out of n that contain the pattern (rarefaction / hypergeometric):
    C(n-k, m) / C(n, m) for m <= n. The plug-in (1-k/n)^m is biased (Jensen), most for rare patterns and large m.
    For m > n no unbiased estimate exists; the plug-in is returned there."""
    from scipy.special import gammaln
    k = np.asarray(k, float)
    if m > n:
        return (1 - k / max(n, 1)) ** m
    out = np.zeros_like(k)
    ok = (n - k) >= m
    out[ok] = np.exp(gammaln(n - k[ok] + 1) - gammaln(n - k[ok] - m + 1) - gammaln(n + 1) + gammaln(n - m + 1))
    return out


def coverage_test(blocks, test_pat, n_orders=8, seed=0, tol=0.03, max_eval_frac=0.5, split="random"):
    """blocks: list of int64 arrays (patterns of the items of one block = one game / basin-year / ...).
    test_pat: patterns of the test items (their empirical distribution is nu).
    Splits blocks into A (estimation) and B (evaluation). Predicts coverage of nested subsets of B with the
    game-level formula sum nu(p)[1-(1-q(p))^m], (1-q)^m estimated without bias from A (pre-registered; the plug-in
    estimate is reported too), and the move-level formula (w from A), and compares
    with the coverage actually reached by B in n_orders random orders. Pass mark: |error| <= tol at every
    m <= max_eval_frac * |A| (beyond that the estimate of q from A itself becomes the limit)."""
    rng = np.random.default_rng(seed)
    tu, tinv = np.unique(test_pat, return_inverse=True)
    nu = np.bincount(tinv, minlength=len(tu)).astype(float)
    nu /= nu.sum()
    dense = []
    for b in blocks:
        i = np.searchsorted(tu, b)
        i[i >= len(tu)] = 0
        keep = tu[i] == b
        dense.append(i[keep])
    nb = len(dense)
    perm = rng.permutation(nb) if split == "random" else np.arange(nb)  # "ordered": A = earlier blocks, B = later
    A, B = perm[: nb // 2], perm[nb // 2:]
    qA = np.zeros(len(tu))
    occ = np.zeros(len(tu))
    n_items_A = 0
    for j in A:
        qA[np.unique(dense[j])] += 1
        occ += np.bincount(dense[j], minlength=len(tu))
        n_items_A += len(blocks[j])
    qA /= max(len(A), 1)
    wA = occ / max(n_items_A, 1)
    mean_len = n_items_A / max(len(A), 1)
    sizes = sorted(set(int(round(x)) for x in np.geomspace(1, max(len(B), 1), 14)))
    sizes = [s for s in sizes if 1 <= s <= len(B)]
    # actual coverage of random m-subsets of B; small m get many draws (one block's coverage varies a lot)
    act, act_sd, n_draws = np.zeros(len(sizes)), np.zeros(len(sizes)), []
    for i, m in enumerate(sizes):
        d = int(max(n_orders, min(400, np.ceil(4000 / m))))
        vals = np.empty(d)
        for o in range(d):
            cov = np.zeros(len(tu), bool)
            for j in rng.choice(B, m, replace=False):
                cov[dense[j]] = True
            vals[o] = nu[cov].sum()
        act[i], act_sd[i] = vals.mean(), vals.std() / np.sqrt(d)
        n_draws.append(d)
    kA, nA = np.round(qA * len(A)), len(A)
    pred_game = np.array([(nu * (1 - noncoverage_unbiased(kA, nA, m))).sum() for m in sizes])
    pred_plugin = np.array([(nu * (1 - (1 - qA) ** m)).sum() for m in sizes])
    pred_move = np.array([(nu * (1 - (1 - wA) ** (m * mean_len))).sum() for m in sizes])
    err = pred_game - act
    lim = max_eval_frac * len(A)
    inside = np.array([m <= lim for m in sizes])
    max_err = float(np.max(np.abs(err[inside]))) if inside.any() else float("nan")
    missing_mass_A = float(nu[qA == 0].sum())
    # diagnostics: where does the error come from? decompose the error at the worst size by q-decile
    worst = int(np.argmax(np.abs(err) * inside)) if inside.any() else 0
    m = sizes[worst]
    order = rng.permutation(B)[:m]
    cov = np.zeros(len(tu), bool)
    for j in order:
        cov[dense[j]] = True
    contrib = nu * ((1 - noncoverage_unbiased(kA, nA, m)) - cov)
    qdec = np.digitize(qA, np.quantile(qA[qA > 0], np.linspace(0, 1, 11)[1:-1])) if (qA > 0).any() else np.zeros(len(qA), int)
    qdec[qA == 0] = -1
    by_dec = {("unseen_in_A" if d == -1 else f"q_decile_{d}"): float(contrib[qdec == d].sum()) for d in np.unique(qdec)}
    # clustering of patterns inside blocks: E[count | present] = l*w/q; 1 means no clustering
    present = qA > 0
    clus = float(np.average((mean_len * wA[present]) / qA[present], weights=nu[present])) if present.any() else float("nan")
    # bootstrap of the prediction over A blocks: is the error inside estimation noise?
    boot = []
    for _ in range(30):
        Ab = rng.choice(A, size=len(A), replace=True)
        qb = np.zeros(len(tu))
        for j in Ab:
            qb[np.unique(dense[j])] += 1
        boot.append([(nu * (1 - noncoverage_unbiased(qb, nA, mm))).sum() for mm in sizes])
    boot = np.array(boot)
    pred_sd = boot.std(0)
    return dict(sizes=sizes, actual=act.tolist(), actual_se=act_sd.tolist(), n_draws=n_draws, pred_game=pred_game.tolist(),
                pred_move=pred_move.tolist(), err_game=err.tolist(), err_move=(pred_move - act).tolist(),
                pred_plugin=pred_plugin.tolist(), err_plugin=(pred_plugin - act).tolist(),
                max_abs_err_plugin=float(np.max(np.abs((pred_plugin - act)[inside]))) if inside.any() else float("nan"),
                eval_limit_blocks=lim, max_abs_err=max_err, pass_=bool(max_err <= tol) if np.isfinite(max_err) else False,
                tol=tol, split=split, n_blocks=nb, n_test=int(len(test_pat)), n_test_patterns=int(len(tu)),
                missing_mass_from_A=missing_mass_A, mean_block_len=mean_len,
                diag=dict(worst_size=m, error_by_q_decile_at_worst=by_dec, within_block_clustering=clus,
                          pred_bootstrap_sd=pred_sd.tolist(),
                          error_over_bootstrap_sd=(np.abs(err) / np.maximum(pred_sd, 1e-9)).tolist()))


# --------------------------------------------------------------------------------------------- regressions
def _logit_fit(X, y, l2=1e-6, iters=100):
    """Penalised logistic regression by Newton's method with step halving: every accepted step raises the penalised
    log-likelihood, so the fit cannot oscillate or diverge to a wrong sign under (quasi-)separation."""
    n, p = X.shape
    b = np.zeros(p)
    ybar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    b[0] = np.log(ybar / (1 - ybar))

    def pll(bb):
        eta = X @ bb
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * l2 * bb @ bb)

    cur = pll(b)
    for _ in range(iters):
        eta = X @ b
        mu = 0.5 * (1 + np.tanh(0.5 * eta))           # stable logistic
        W = np.maximum(mu * (1 - mu), 1e-12)
        H = X.T @ (X * W[:, None]) + l2 * np.eye(p)
        g = X.T @ (y - mu) - l2 * b
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        while t > 1e-8:
            nb = b + t * step
            new = pll(nb)
            if new >= cur - 1e-12:
                break
            t *= 0.5
        if t <= 1e-8:
            break
        b, gain, cur = nb, new - cur, new
        if np.max(np.abs(t * step)) < 1e-8 or gain < 1e-10:
            break
    eta = X @ b
    ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    mu = 0.5 * (1 + np.tanh(0.5 * eta))
    try:
        cov = np.linalg.inv(X.T @ (X * np.maximum(mu * (1 - mu), 1e-12)[:, None]) + l2 * np.eye(p))
    except np.linalg.LinAlgError:
        cov = np.full((p, p), np.nan)
    return b, ll, cov


def _ols_fit(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    n, p = X.shape
    s2 = float(r @ r) / max(n - p, 1)
    ll = -0.5 * n * (np.log(2 * np.pi * max(float(r @ r) / n, 1e-300)) + 1)
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        cov = np.full((p, p), np.nan)
    return b, ll, cov


def _fit(X, y, binary):
    return _logit_fit(X, y) if binary else _ols_fit(X, y)


def _std(Z):
    mu = Z.mean(0)
    sd = Z.std(0)
    sd[sd == 0] = 1
    return (Z - mu) / sd


def witness_glm(y, counts, controls, clusters, binary, levels=LEVELS, max_n=300_000, n_boot=60, seed=0,
                strata=None, alpha=0.01, min_events=30):
    """H2 / H2c. y: error (0/1 if binary, else a continuous error such as log normalised error).
    counts: (n, K) witness counts per level. controls: (n, c) numeric (already one-hot). clusters: (n,) block ids.
    Returns the likelihood-ratio test of all witness terms over controls, drop-one tests, single-level AIC
    (effective granularity), cluster-bootstrap CIs, and diagnostics."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    n0 = len(y)
    idx = np.arange(n0)
    if n0 > max_n:
        idx = np.sort(rng.choice(n0, max_n, replace=False))
    y, C = y[idx], np.log1p(np.asarray(counts, float)[idx])
    Z = np.asarray(controls, float)[idx] if controls is not None and np.size(controls) else np.zeros((len(y), 0))
    cl = np.asarray(clusters)[idx]
    keep_ctrl = Z.std(0) > 0 if Z.shape[1] else np.zeros(0, bool)
    Z = _std(Z[:, keep_ctrl]) if Z.shape[1] else Z
    var_ok = C.std(0) > 0
    dropped_const = [levels[k] for k in range(C.shape[1]) if not var_ok[k]]
    all_levels = tuple(levels)
    n_err = int(y.sum()) if binary else None
    if binary and min(n_err, len(y) - n_err) < min_events:
        return dict(n=int(len(y)), n_total=int(n0), binary=True, mean_err=float(y.mean()), pass_=False, p_all=None,
                    effective_level=None, n_errors=n_err, alpha=alpha,
                    skipped=f"too few errors to fit a regression ({n_err} errors; need {min_events})")
    levels = tuple(levels[k] for k in range(C.shape[1]) if var_ok[k])
    if not levels:
        return dict(n=int(len(y)), n_total=int(n0), binary=bool(binary), mean_err=float(y.mean()), pass_=False,
                    p_all=float("nan"), effective_level=None, skipped="every witness-count column is constant",
                    dropped_constant_levels=dropped_const, alpha=alpha)
    C = C[:, var_ok]
    Cs = (C - C.mean(0)) / C.std(0)
    one = np.ones((len(y), 1))
    X0 = np.hstack([one, Z])
    X1 = np.hstack([X0, Cs])
    b0, ll0, _ = _fit(X0, y, binary)
    b1, ll1, cov1 = _fit(X1, y, binary)
    K = Cs.shape[1]
    lr = 2 * (ll1 - ll0)
    p_all = float(_st.chi2.sf(max(lr, 0), K))
    coefs = b1[-K:]
    se = np.sqrt(np.clip(np.diag(cov1)[-K:], 0, None))
    drop = {}
    for k in range(K):
        Xd = np.hstack([X0, np.delete(Cs, k, axis=1)])
        _, lld, _ = _fit(Xd, y, binary)
        drop[levels[k]] = float(_st.chi2.sf(max(2 * (ll1 - lld), 0), 1))
    aic = {}
    for k in range(K):
        Xs = np.hstack([X0, Cs[:, [k]]])
        _, lls, _ = _fit(Xs, y, binary)
        aic[levels[k]] = float(2 * Xs.shape[1] - 2 * lls)
    aic0 = float(2 * X0.shape[1] - 2 * ll0)
    eff = min(aic, key=aic.get)
    # cluster bootstrap of the witness coefficients
    ucl, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ucl))]
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ucl), len(ucl))
        ii = np.concatenate([members[g] for g in pick])
        if len(ii) > 4 * max_n:
            ii = rng.choice(ii, 4 * max_n, replace=False)
        try:
            bb, _, _ = _fit(X1[ii], y[ii], binary)
            boots.append(bb[-K:])
        except Exception:  # noqa: BLE001
            pass
    boots = np.array(boots) if boots else np.full((1, K), np.nan)
    ci = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    # ---- diagnostics
    raw_counts = np.asarray(counts)[idx][:, var_ok]
    curve = {}
    for k in range(K):
        bins = count_bin(raw_counts[:, k])
        curve[levels[k]] = {COUNT_BIN_NAMES[b]: dict(n=int((bins == b).sum()), mean_err=float(y[bins == b].mean()))
                            for b in range(len(COUNT_BIN_NAMES)) if (bins == b).sum() > 0}
    corr = np.corrcoef(C.T) if K > 1 else np.ones((1, 1))
    try:
        vif = np.diag(np.linalg.inv(np.corrcoef(np.hstack([Z, C]).T)))[-K:] if Z.shape[1] else np.diag(np.linalg.inv(corr))
    except np.linalg.LinAlgError:
        vif = np.full(K, np.nan)
    mde = 3.42 * se  # minimal effect detectable at p<0.01 with 80% power (two-sided z), per level
    eff_k = list(levels).index(eff)
    inside = raw_counts[:, eff_k] > 0
    in_out = dict(err_inside_closure=float(y[inside].mean()) if inside.any() else None,
                  err_outside_closure=float(y[~inside].mean()) if (~inside).any() else None,
                  share_outside=float((~inside).mean()))
    if binary:
        pr2 = 1 - ll1 / ll0 if ll0 != 0 else float("nan")
    else:
        pr2 = 1 - np.exp(2 * (ll0 - ll1) / len(y))
    strat = {}
    if strata is not None:
        s = np.asarray(strata)[idx]
        for v in np.unique(s):
            m = s == v
            if m.sum() < 200 or y[m].std() == 0:
                continue
            try:
                _, l0, _ = _fit(X0[m], y[m], binary)
                bb, l1, _ = _fit(X1[m], y[m], binary)
                strat[str(v)] = dict(n=int(m.sum()), p=float(_st.chi2.sf(max(2 * (l1 - l0), 0), K)),
                                     coefs=dict(zip(levels, map(float, bb[-K:]))), mean_err=float(y[m].mean()))
            except Exception:  # noqa: BLE001
                pass
    return dict(n=int(len(y)), n_total=int(n0), binary=bool(binary), mean_err=float(y.mean()), lr=float(lr),
                p_all=p_all, pass_=bool(p_all < alpha), alpha=alpha,
                coefs=dict(zip(levels, map(float, coefs))), se=dict(zip(levels, map(float, se))),
                ci95=dict(zip(levels, [[float(ci[0, k]), float(ci[1, k])] for k in range(K)])),
                drop_one_p=drop, aic=aic, aic_controls_only=aic0, effective_level=eff,
                dropped_constant_levels=dropped_const, levels_tested=list(levels), all_levels=list(all_levels),
                diag=dict(curve_by_count_bin=curve, log_count_corr=corr.tolist(), vif=list(map(float, vif)),
                          min_detectable_coef=dict(zip(levels, map(float, mde))), pseudo_r2_gain=float(pr2),
                          closure_split=in_out, strata=strat, n_clusters=int(len(ucl)),
                          n_boot_ok=int(np.isfinite(boots).all(1).sum())))


def spearman_boot(x, y, n_boot=1000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return dict(rho=float("nan"), ci95=[None, None], n=int(len(x)))
    rho = float(_st.spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            bs.append(_st.spearmanr(x[i], y[i]).statistic)
    return dict(rho=rho, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else [None, None],
                n=int(len(x)), p=float(_st.spearmanr(x, y).pvalue))


def auroc(score, label):
    """P(score of a random positive > score of a random negative), ties count half. label 1 = error."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _st.rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_compare(scores, label, clusters, n_boot=200, seed=0, max_n=400_000):
    """AUROC of each score for detecting errors, with cluster-bootstrap CIs and CIs of the difference
    between 'witness' and every other score."""
    rng = np.random.default_rng(seed)
    label = np.asarray(label, bool)
    idx = np.arange(len(label))
    if len(idx) > max_n:
        idx = rng.choice(len(idx), max_n, replace=False)
    lab = label[idx]
    cl = np.asarray(clusters)[idx]
    sc = {k: np.asarray(v, float)[idx] for k, v in scores.items()}
    base = {k: auroc(v, lab) for k, v in sc.items()}
    ucl, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ucl))]
    bs = {k: [] for k in sc}
    for _ in range(n_boot):
        ii = np.concatenate([members[g] for g in rng.integers(0, len(ucl), len(ucl))])
        for k, v in sc.items():
            bs[k].append(auroc(v[ii], lab[ii]))
    out = dict(auroc=base, ci95={k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in bs.items()},
               n=int(len(lab)), error_rate=float(lab.mean()))
    if "witness" in sc:
        w = np.array(bs["witness"])
        out["diff_vs_witness"] = {k: dict(mean=float(np.nanmean(w - np.array(v))),
                                          ci95=[float(np.nanpercentile(w - np.array(v), 2.5)),
                                                float(np.nanpercentile(w - np.array(v), 97.5))])
                                  for k, v in bs.items() if k != "witness"}
    return out


# --------------------------------------------------------------------------------------------- curation (R6)
def greedy_curation(block_sets, nu_dense, budget, seed=0):
    """Lazy greedy maximisation of sum_p nu(p) * 1[p covered] over blocks. block_sets: list of dense int arrays
    (unique pattern ids per block, already restricted to patterns with nu>0). Returns chosen block indices in
    order and the objective after each pick. Guarantee (R6): >= (1-1/e) of the optimum for every prefix."""
    import heapq
    nu = np.asarray(nu_dense, float)
    covered = np.zeros(len(nu), bool)
    heap = [(-float(nu[s].sum()), i) for i, s in enumerate(block_sets)]
    rng = random.Random(seed)
    rng.shuffle(heap)  # random tie-breaking
    heapq.heapify(heap)
    chosen, obj, total = [], [], 0.0
    while heap and len(chosen) < budget:
        negg, i = heapq.heappop(heap)
        s = block_sets[i]
        g = float(nu[s[~covered[s]]].sum())
        if heap and g < -heap[0][0] - 1e-15:
            heapq.heappush(heap, (-g, i))
            continue
        chosen.append(i)
        covered[s] = True
        total += g
        obj.append(total)
    return chosen, obj


def dense_sets(blocks, ref_patterns):
    """Map each block's patterns to dense ids of ref_patterns (sorted unique); drop patterns not in ref."""
    out = []
    for b in blocks:
        i = np.searchsorted(ref_patterns, b)
        i[i >= len(ref_patterns)] = 0
        out.append(np.unique(i[ref_patterns[i] == b]))
    return out


def coverage_of(block_sets, nu_dense, chosen):
    cov = np.zeros(len(nu_dense), bool)
    for i in chosen:
        cov[block_sets[i]] = True
    return float(np.asarray(nu_dense)[cov].sum())


# --------------------------------------------------------------------------------------------- effects
def effect_with_ci(a, b, clusters_a=None, clusters_b=None, n_boot=500, seed=0, ratio=True):
    """Mean of a vs mean of b (e.g. error after deletion vs before) with bootstrap CI (by cluster if given)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)

    def resample(x, cl):
        if cl is None:
            return x[rng.integers(0, len(x), len(x))]
        u, inv = np.unique(cl, return_inverse=True)
        mem = [np.where(inv == g)[0] for g in range(len(u))]
        return x[np.concatenate([mem[g] for g in rng.integers(0, len(u), len(u))])]

    ma, mb = float(a.mean()), float(b.mean())
    bs = []
    for _ in range(n_boot):
        ra, rb = resample(a, clusters_a).mean(), resample(b, clusters_b).mean()
        bs.append(ra / rb if ratio and rb > 0 else ra - rb)
    est = ma / mb if ratio and mb > 0 else ma - mb
    return dict(a=ma, b=mb, est=float(est), kind="ratio" if ratio else "difference",
                ci95=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], n_a=int(len(a)), n_b=int(len(b)))


# --------------------------------------------------------------------------------------------- reports
def md_table(rows, cols):
    if not rows:
        return "_(no rows)_\n"
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        out += "| " + " | ".join(_fmt(r.get(c, "")) for c in cols) + " |\n"
    return out


def _fmt(v):
    if isinstance(v, float):
        if not np.isfinite(v):
            return "n/a"
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)
