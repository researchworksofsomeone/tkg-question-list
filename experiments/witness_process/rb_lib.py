"""Reciprocal Bayes forecasting (RB): a second, exact route to the forward posterior.

For an event (s, r, o, t):  P(o | s, r) = P(s | o, r^-1) * P(o in the r^-1 subject role) / P(s in the r subject role).
The last factor does not depend on o, so ranking candidates o by the forward posterior is the same as ranking them by
  log P(s | o, r^-1)  +  log P(o active in role r^-1).
The two routes use different histories (s's for the forward route, o's for the reverse route), so their errors are
partly independent and a weighted combination reduces the error of either alone.

Here: forward route = the 4-seed closure-learner ensemble (z-scores) and the forward witness process (WP); reverse
route = the witness process evaluated at the reverse question (o, r^-1, ?, t) for the single target s; activity =
decayed counts of o in the r^-1 subject role and overall. Variants (each fitted on VALID by listwise softmax
cross-entropy over the ensemble's candidates, test scored once):
  V0 ensemble | V1 + forward WP | V2 + reverse WP | V3 + reverse WP + activity | V4 all
V3 vs V0 is the reciprocal gain; V4 vs V1 is what reciprocity adds beyond the forward process.
Uses the WP parameters already fitted on train (bucket witness_process/state); the reverse route uses the
no-two-hop variant (its train likelihood is within 0.1% of the full model on every dataset).
"""
import os, json, time, math
import numpy as np
import wp_lib as W

FEATS = ("z", "fwd", "rev", "act_rel", "act_all")
VARIANTS_RB = {"V0_ensemble": ("z",), "V1_fwd": ("z", "fwd"), "V2_rev": ("z", "rev"),
               "V3_rev_act": ("z", "rev", "act_rel", "act_all"), "V4_all": FEATS}


def stats_of(TL, e, t):
    if TL._cache_t != t:
        TL._cache_t, TL._cache = t, {}
    S = TL._cache.get(e)
    if S is None:
        S = TL._cache[e] = W.SubjectStats(TL, e, t)
    return S


class Reverse:
    """log P_WP(s | o, r^-1, t) for many contexts o and one target s, plus o's activity, without building any
    full distribution: each level needs only the count at s and the totals (C, D) of the context."""

    def __init__(self, TL, P):
        if P["on"][1]:
            raise ValueError("the reverse route needs a parameter set without the two-hop level")
        self.TL, self.P, self.N = TL, P, TL.N
        self.g = float(P["gamma"]); self.th = P["theta"]; self.d = P["d"]; self.on = P["on"]
        self.t = None

    def _reset(self, t):
        if self.t != t:
            self.t, self.rel, self.o2, self.o3 = t, {}, {}, {}

    def scores(self, s, rinv, t, O):
        self._reset(t)
        TL, th, d, on, g = self.TL, self.th, self.d, self.on, self.g
        p0 = 1.0 / self.N
        if on[0]:
            if rinv not in self.rel:
                row = TL.cont[rinv].astype(np.float64)
                self.rel[rinv] = (row.sum(), np.minimum(row, d[0]).sum())
            C0, D0 = self.rel[rinv]
            if C0 > 0:
                p0 = (max(TL.cont[rinv, s] - d[0], 0.0) + (th[0] + D0) * p0) / (th[0] + C0)
        b = np.empty(len(O)); a3 = np.empty(len(O)); a2 = np.empty(len(O))
        o2, o3, ss = self.o2, self.o3, np.searchsorted
        for i, o in enumerate(O.tolist()):
            e2 = o2.get(o)
            if e2 is None:
                S = stats_of(TL, o, t)
                c2 = S.c2(g)
                e2 = o2[o] = (c2.sum(), np.minimum(c2, d[2]).sum(), S.u2, c2, S)
            C2, D2, u2, c2, S = e2
            e3 = o3.get((o, rinv))
            if e3 is None:
                c3 = S.c3(rinv, g, TL)
                e3 = o3[(o, rinv)] = (c3.sum(), np.minimum(c3, d[3]).sum(), S.stream(rinv, TL)["u3"], c3)
            C3, D3, u3, c3 = e3
            p = p0
            if on[2] and C2 > 0:
                j = ss(u2, s)
                cs = c2[j] if j < len(u2) and u2[j] == s else 0.0
                p = (max(cs - d[2], 0.0) + (th[2] + D2) * p) / (th[2] + C2)
            if on[3] and C3 > 0:
                j = ss(u3, s)
                cs = c3[j] if j < len(u3) and u3[j] == s else 0.0
                p = (max(cs - d[3], 0.0) + (th[3] + D3) * p) / (th[3] + C3)
            b[i] = math.log(p); a3[i] = math.log(C3 + 1e-3); a2[i] = math.log(C2 + 1e-3)
        return b, a3, a2


def question_features(TL, Pf, rev, ens_entry, s, r, o, t, hop_row):
    """Candidate matrix (n_cand, 5) for one question, the answer's index in it (-1 if not a candidate), its level."""
    U, z = ens_entry
    q = W.QueryCtx.build(TL, s, r, t, hop_row)
    p = W.distribution(q, TL.N, Pf)
    lev = W.levels_vector(q, TL.N, TL.seen)
    rinv = r + TL.NR2 // 2 if r < TL.NR2 // 2 else r - TL.NR2 // 2
    b, a3, a2 = rev.scores(s, rinv, t, U)
    X = np.stack([z, np.log(p[U]), b, a3, a2], 1).astype(np.float32)
    j = np.searchsorted(U, o)
    ans = int(j) if j < len(U) and U[j] == o else -1
    return X, ans, int(lev[o])


# ------------------------------------------------------------------------------------------------- fitting
def _pack(Xs, ans):
    keep = [i for i, a in enumerate(ans) if a >= 0]
    lens = np.array([len(Xs[i]) for i in keep]); starts = np.r_[0, np.cumsum(lens)[:-1]]
    X = np.concatenate([Xs[i] for i in keep]).astype(np.float64)
    tgt = starts + np.array([ans[i] for i in keep])
    return X, starts, lens, tgt


def fit_weights(X, starts, lens, tgt, cols, l2=1e-4):
    """Listwise softmax cross-entropy over each question's candidates (answer present), linear in the features."""
    from scipy.optimize import minimize
    Xc = X[:, cols]
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-9
    Xs = (Xc - mu) / sd
    seg = np.repeat(np.arange(len(starts)), lens)

    def f(w):
        sc = Xs @ w
        m = np.maximum.reduceat(sc, starts)
        e = np.exp(sc - m[seg])
        Z = np.add.reduceat(e, starts)
        nll = -(sc[tgt] - m - np.log(Z)).mean() + l2 * (w @ w)
        pr = e / Z[seg]
        g = (np.add.reduceat(pr[:, None] * Xs, starts) - Xs[tgt]).mean(0) + 2 * l2 * w
        return nll, g

    w0 = np.zeros(len(cols)); w0[0] = 1.0
    r = minimize(f, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    return dict(w=(r.x / sd).tolist(), b=float(-(r.x / sd) @ mu), nll=float(r.fun), cols=list(cols))


def rr_in_set(sc, a):
    if a < 0:
        return 0.0
    so = sc[a]
    return 1.0 / (1 + (sc > so).sum() + ((sc == so).sum() - 1) / 2)


# ------------------------------------------------------------------------------------------------- one dataset
def run_dataset(D, store, cfg, cache_dir):
    ds = D["name"]; t_start = time.time()
    pj = f"state/{ds}_params.json"
    full = f"witness_process/{pj}"
    dst = os.path.join(cache_dir, f"wp_{ds}_params.json")
    store.get_full(full, dst)
    js = json.load(open(dst))
    Pf, Pr = js["params"], js["variants"]["no_two_hop"]
    log_ = W.log
    log_(f"{ds}: forward WP selected={Pf.get('selected_from')} gamma {Pf['gamma']}; reverse WP (no two-hop) gamma {Pr['gamma']}")
    TL = W.Timeline(D)
    ens = W.load_ensemble(store, ds, cache_dir)
    for split in ("valid", "test"):
        have = set(map(tuple, TL.sp[split].tolist()))
        if set(ens[split]) != have:
            raise ValueError(f"{ds} {split}: ensemble dumps and data list different questions")
    log_(f"  {ds}: ensemble dumps aligned with the data")
    rev = Reverse(TL, Pr)
    cols_of = {v: [FEATS.index(c) for c in cs] for v, cs in VARIANTS_RB.items()}
    # ---------------- valid: features in memory (deterministic; recomputed if the session stops), weights fitted
    wrel = f"state/{ds}_rb_weights.json"
    if store.exists(wrel):
        store.pull(wrel); Wt = json.load(open(store.lpath(wrel)))
        log_(f"  {ds}: weights read from the bucket")
    else:
        t0 = time.time()
        Xs, ans = _pass(TL, Pf, rev, ens["valid"], TL.sp["valid"], None, None)
        X, starts, lens, tgt = _pack(Xs, ans)
        Wt = {v: fit_weights(X, starts, lens, tgt, c) for v, c in cols_of.items()}
        vm = {}
        for v, wv in Wt.items():
            vm[v] = float(np.mean([rr_in_set(Xs[i][:, wv["cols"]] @ np.array(wv["w"]), a) for i, a in enumerate(ans)]))
        Wt["_valid_MRR"] = vm; Wt["_seconds"] = time.time() - t0; Wt["_n_valid"] = len(ans)
        store.save_json(wrel, Wt)
        log_(f"  {ds}: weights fitted on valid in {time.time() - t0:.0f}s; valid MRR " +
             ", ".join(f"{k} {100 * v:.2f}" for k, v in vm.items()))
        del Xs, X
    # ---------------- test: per-chunk results, exact resume
    Q = TL.sp["test"]; Q = Q[np.argsort(Q[:, 3], kind="stable")]
    times = np.unique(Q[:, 3]); chunks = np.array_split(times, max(1, int(math.ceil(len(times) / cfg["chunk_times"]))))
    for ci, ch in enumerate(chunks):
        rel = f"arrays/{ds}_test_chunk{ci:03d}.npz"
        if store.exists(rel):
            continue
        t0 = time.time()
        Qc = Q[np.isin(Q[:, 3], ch)]
        Xs, ans, levs = _pass(TL, Pf, rev, ens["test"], Qc, None, None, want_level=True)
        out = dict(q=Qc, lev=np.array(levs, np.int8), ans_in_set=np.array([a >= 0 for a in ans]))
        for v in VARIANTS_RB:
            wv = Wt[v]
            out[f"rr_{v}"] = np.array([rr_in_set(Xs[i][:, wv["cols"]] @ np.array(wv["w"]), a) for i, a in enumerate(ans)])
        store.save_npz(rel, **out)
        log_(f"  {ds} test: chunk {ci + 1}/{len(chunks)} ({len(Qc)} questions, {time.time() - t0:.0f}s, "
             f"V0 {100 * out['rr_V0_ensemble'].mean():.2f} V3 {100 * out['rr_V3_rev_act'].mean():.2f} V4 {100 * out['rr_V4_all'].mean():.2f})")
    res = analyse(ds, store, len(chunks), Wt)
    res["seconds_this_session"] = time.time() - t_start
    store.save_json(f"results/{ds}.json", res)
    return res


def _pass(TL, Pf, rev, ens_split, Q, _a, _b, want_level=False):
    Q = Q[np.argsort(Q[:, 3], kind="stable")]
    Xs, ans, levs = [], [], []
    for t in np.unique(Q[:, 3]):
        TL.advance_to(int(t))
        Qt = Q[Q[:, 3] == t]
        S, inv = np.unique(Qt[:, 0], return_inverse=True)
        R = TL.two_hop_rows(S)
        for i, (s, r, o, _) in enumerate(Qt.tolist()):
            X, a, lv = question_features(TL, Pf, rev, ens_split[(s, r, o, int(t))], s, r, o, int(t), R[inv[i]])
            Xs.append(X); ans.append(a); levs.append(lv)
    return (Xs, ans, levs) if want_level else (Xs, ans)


def analyse(ds, store, nchunks, Wt):
    parts = []
    for ci in range(nchunks):
        rel = f"arrays/{ds}_test_chunk{ci:03d}.npz"
        if not os.path.exists(store.lpath(rel)):
            store.pull(rel)
        parts.append(dict(np.load(store.lpath(rel))))
    T = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    lev = T["lev"].astype(int)
    res = dict(dataset=ds, weights={k: v for k, v in Wt.items()}, test_MRR={}, vs={}, per_level={})
    for v in VARIANTS_RB:
        res["test_MRR"][v] = float(T[f"rr_{v}"].mean())
    rng = np.random.default_rng(0)
    for a, b in (("V3_rev_act", "V0_ensemble"), ("V4_all", "V0_ensemble"), ("V4_all", "V1_fwd"), ("V2_rev", "V0_ensemble")):
        dlt = T[f"rr_{a}"] - T[f"rr_{b}"]
        bs = np.array([dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(2000)])
        res["vs"][f"{a} - {b}"] = dict(delta=float(dlt.mean()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                       p_one_sided=float((bs <= 0).mean()))
    for k in range(5):
        m = lev == k
        if m.any():
            res["per_level"][W.LEVELS[k]] = dict(n=int(m.sum()), **{v: float(T[f"rr_{v}"][m].mean()) for v in VARIANTS_RB})
    d = res["vs"]["V3_rev_act - V0_ensemble"]
    res["kill_K_RB_pass_this_dataset"] = bool(100 * d["delta"] >= 0.3 and d["p_one_sided"] < 0.01)
    return res


def report(results):
    L = ["# Reciprocal Bayes forecasting (test MRR x100; weights fitted on valid, test scored once)\n",
         "| dataset | V0 ensemble | V1 +fwd WP | V2 +reverse | V3 +reverse+activity | V4 all | V3-V0 [95% CI] | p | V4-V1 | p |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for ds, r in results.items():
        m, a, b = r["test_MRR"], r["vs"]["V3_rev_act - V0_ensemble"], r["vs"]["V4_all - V1_fwd"]
        L.append(f"| {ds} | " + " | ".join(f"{100 * m[v]:.2f}" for v in VARIANTS_RB)
                 + f" | {100 * a['delta']:+.2f} [{100 * a['ci95'][0]:+.2f}, {100 * a['ci95'][1]:+.2f}] | {a['p_one_sided']:.4f}"
                 + f" | {100 * b['delta']:+.2f} | {b['p_one_sided']:.4f} |")
    L.append("\n## Per witness level (test MRR x100): V0 -> V3\n")
    L.append("| dataset | " + " | ".join(W.LEVELS) + " |")
    L.append("|---|" + "---|" * 5)
    for ds, r in results.items():
        pl = r["per_level"]
        L.append(f"| {ds} | " + " | ".join(f"{100 * pl[k]['V0_ensemble']:.1f} -> {100 * pl[k]['V3_rev_act']:.1f}" if k in pl else "-" for k in W.LEVELS) + " |")
    L.append("\n## Fitted weights of V4 (per unit of each feature) and valid MRR\n")
    for ds, r in results.items():
        w = r["weights"]["V4_all"]
        L.append(f"- {ds}: " + ", ".join(f"{FEATS[c]} {wv:+.3f}" for c, wv in zip(w["cols"], w["w"]))
                 + "; valid MRR " + ", ".join(f"{k} {100 * v:.2f}" for k, v in r["weights"]["_valid_MRR"].items()))
    n = sum(r["kill_K_RB_pass_this_dataset"] for r in results.values())
    L.append(f"\n**Pre-registered kill test (run log #127): V3 - V0 >= +0.3 MRR with p < 0.01 on >= 3 of {len(results)} datasets: {n} passed.**\n")
    return "\n".join(L) + "\n"
