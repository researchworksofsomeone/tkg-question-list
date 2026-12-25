"""Market-clearing answer prices for TKG forecasting (run log #130).

Every question of a day is a buyer that takes exactly one answer; every entity is a seller whose supply is the number
of times it is expected to be an answer that day, estimated from history only. An independent per-question softmax
ignores supply: popular entities are "sold" to far more questions than they can serve. The entropic unbalanced
optimal-transport plan between the day's questions and the entities (Sinkhorn scaling) clears this market. Its dual
variable log v_e is a per-day price of entity e, and the cleared score of candidate e for question q is
    tau * z_qe + log v_e .
With rho = 0 the market is switched off (v = 1) and the ensemble is recovered exactly.

Variants (all parameters fitted on VALID, test scored once):
  V0          the 4-seed closure-learner ensemble (z-scores)
  M_hist      market with history supply  c_e = n_t * pi_e(t), pi from exponentially decayed participation before t
  M_flat      market with flat supply (no history; pure hubness correction, the analogue of inverted softmax)
  M_hist_lag  strictly online: prices cleared on day t-1's questions, applied to day t (no use of day t's question set)
Kill test: M_hist - V0 >= +0.3 MRR with paired bootstrap p < 0.01 on >= 3 of 5 datasets, AND M_hist_lag keeps at
least half of that gain (otherwise the gain is attributed to same-day question-set information and reported so).
"""
import os, time, json, math
import numpy as np
import wp_lib as W

TAUS = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
RHOS = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
HALF = np.array([1.0, 3.0, 7.0, 30.0, 365.0, np.inf])      # supply half-life in time steps
BETAS = np.array([0.01, 0.1, 1.0])                          # supply smoothing (pseudo-count per entity)
N_ITER = 60
VARIANTS = ("V0", "M_hist", "M_flat", "M_hist_lag")


# ------------------------------------------------------------------------------------------------- supply
def supply_tables(D, times_needed, half):
    """Decayed participation counts S_t[e] = sum over facts before t of 2^(-(t - tau)/half), entity as subject or
    object (questions include inverses, so both are answers). Returns {t: dense vector} for t in times_needed."""
    NE = D["NE"]
    allf = np.concatenate([D["splits"][k] for k in ("train", "valid", "test")])
    T = int(allf[:, 3].max()) + 1
    cnt_t = np.bincount(allf[:, 3], minlength=T)
    order = np.argsort(allf[:, 3], kind="stable")
    ent = np.concatenate([allf[order, 0], allf[order, 2]])
    tt = np.concatenate([allf[order, 3], allf[order, 3]])
    o2 = np.argsort(tt, kind="stable"); ent, tt = ent[o2], tt[o2]
    starts = np.searchsorted(tt, np.arange(T + 1))
    need = set(int(t) for t in times_needed)
    g = 1.0 if np.isinf(half) else 2.0 ** (-1.0 / half)
    S = np.zeros(NE)
    out = {}
    for t in range(T):
        if t in need:
            out[t] = S.copy()
        S *= g
        np.add.at(S, ent[starts[t]:starts[t + 1]], 1.0 if np.isinf(half) else g)
    del cnt_t
    return out


# ------------------------------------------------------------------------------------------------- one day's market
class Day:
    """The candidate lists of one day's questions, packed: rows, local column ids, scores."""

    def __init__(self, items):
        # items: list of (U int64, z float, answer index in U or -1)
        self.n = len(items)
        lens = np.array([len(U) for U, _, _ in items])
        self.starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        self.lens = lens
        allU = np.concatenate([U for U, _, _ in items])
        self.cols, self.col = np.unique(allU, return_inverse=True)
        z = np.concatenate([zz for _, zz, _ in items])
        mx = np.maximum.reduceat(z, self.starts)
        self.zc = z - np.repeat(mx, lens)                 # row max = 0 (numerical safety)
        self.ans = np.array([a for _, _, a in items])
        self.row = np.repeat(np.arange(self.n), lens)

    def K(self, tau):
        if getattr(self, "_tau", None) != tau:
            self._tau, self._K = tau, np.exp(tau * self.zc)
        return self._K

    def prices(self, tau, rho, c):
        """Unbalanced entropic OT, rows exact (one answer per question), columns KL-relaxed to supply c (over
        self.cols). Returns log v (per local column). rho = 0 -> zeros."""
        if rho <= 0:
            return np.zeros(len(self.cols))
        K = self.K(tau)
        a = rho / (rho + 1.0)
        logv = np.zeros(len(self.cols))
        for _ in range(N_ITER):
            Kv = K * np.exp(logv[self.col])
            u = 1.0 / np.add.reduceat(Kv, self.starts)          # row scaling: each question buys one answer
            demand = np.bincount(self.col, weights=K * u[self.row], minlength=len(self.cols))
            new = a * (np.log(c + 1e-300) - np.log(demand + 1e-300))
            if np.max(np.abs(new - logv)) < 1e-6:
                logv = new
                break
            logv = new
        return logv

    def rr(self, tau, logv):
        """Reciprocal rank (ties half) of each question's answer under tau*z + logv; 0 if the answer is not a candidate."""
        sc = tau * self.zc + logv[self.col]
        ok = self.ans >= 0
        so = np.full(self.n, np.inf)
        so[ok] = sc[self.starts[ok] + self.ans[ok]]
        gt = np.bincount(self.row, weights=(sc > so[self.row]), minlength=self.n)
        eq = np.bincount(self.row, weights=(sc == so[self.row]), minlength=self.n)
        return np.where(ok, 1.0 / (1 + gt + (eq - 1) / 2), 0.0)

    def excess_demand(self, tau, c):
        """Total variation between the softmax's implied demand and supply, per question (diagnostic)."""
        K = self.K(tau)
        p = K / np.repeat(np.add.reduceat(K, self.starts), self.lens)
        d = np.bincount(self.col, weights=p, minlength=len(self.cols))
        return 0.5 * np.abs(d - c).sum() / self.n


def build_days(ens_split, Q):
    """{t: Day} for one split, from the ensemble's {(s,r,o,t): (U, z)}."""
    days = {}
    Q = Q[np.argsort(Q[:, 3], kind="stable")]
    for t in np.unique(Q[:, 3]):
        items = []
        for s, r, o, tt in Q[Q[:, 3] == t].tolist():
            U, z = ens_split[(s, r, o, tt)]
            j = np.searchsorted(U, o)
            items.append((U, np.asarray(z, np.float64), int(j) if j < len(U) and U[j] == o else -1))
        days[int(t)] = Day(items)
    return days


def supply_vec(day, S_t, beta, flat=False):
    """Supply over the day's columns, summing to the number of questions whose answer the candidates can cover."""
    if flat:
        w = np.ones(len(day.cols))
    else:
        w = S_t[day.cols] + beta
    return day.n * w / w.sum()


def split_rr(days, tau, rho, Sd, beta, mode):
    """mode: 'none' | 'hist' | 'flat' | 'lag'. Returns per-question RR in day order."""
    out, prev = [], None
    for t in sorted(days):
        d = days[t]
        if mode == "none" or rho <= 0:
            lv = np.zeros(len(d.cols))
        elif mode == "lag":
            lv = np.zeros(len(d.cols))
            if prev is not None:                      # yesterday's prices, mapped onto today's columns
                pc, pl = prev
                j = np.searchsorted(pc, d.cols); j = np.minimum(j, len(pc) - 1)
                hit = pc[j] == d.cols
                lv[hit] = pl[j[hit]]
        else:
            lv = d.prices(tau, rho, supply_vec(d, Sd[t], beta, flat=(mode == "flat")))
        out.append(d.rr(tau, lv))
        if mode == "lag" and rho > 0:
            prev = (d.cols, d.prices(tau, rho, supply_vec(d, Sd[t], beta)))
    return np.concatenate(out)


def fit_tau(days):
    """Temperature of the ensemble softmax by valid log-likelihood (answers inside the candidate set)."""
    best = None
    for tau in TAUS:
        ll, n = 0.0, 0
        for d in days.values():
            K = tau * d.zc
            lse = np.log(np.add.reduceat(np.exp(K), d.starts))
            ok = d.ans >= 0
            ll += (K[d.starts[ok] + d.ans[ok]] - lse[ok]).sum(); n += ok.sum()
        if best is None or ll / n > best[1]:
            best = (float(tau), ll / n)
    return best[0]


def paired_boot(a, b, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = a - b
    m = d.mean()
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))) if m != 0 else 1.0
    return float(100 * m), [float(100 * np.quantile(bs, 0.025)), float(100 * np.quantile(bs, 0.975))], p


# ------------------------------------------------------------------------------------------------- one dataset
def run_dataset(D, store, cache_dir, log=W.log):
    ds = D["name"]; t0 = time.time()
    rel = f"results/{ds}.json"
    ens = W.load_ensemble(store, ds, cache_dir)
    Qv, Qt = D["splits"]["valid"], D["splits"]["test"]
    Qv = W.with_inverse(Qv, D["NR"]); Qt = W.with_inverse(Qt, D["NR"])
    for split, Q in (("valid", Qv), ("test", Qt)):
        if set(ens[split]) != set(map(tuple, Q.tolist())):
            raise ValueError(f"{ds} {split}: ensemble dumps and data list different questions")
    dv, dt = build_days(ens["valid"], Qv), build_days(ens["test"], Qt)
    del ens
    log(f"  {ds}: {len(dv)} valid days, {len(dt)} test days, packed")
    tau = fit_tau(dv)
    times = sorted(set(dv) | set(dt))
    sup = {}

    def S(h):
        if h not in sup:
            sup[h] = supply_tables(D, times, h)
        return sup[h]

    memo = {}

    def vm(rho, h, beta, mode):
        key = (float(rho), float(h), float(beta), mode if rho > 0 else "none")
        if key not in memo:
            memo[key] = float(split_rr(dv, tau, rho, S(h), beta, mode).mean())
        return memo[key]

    # ---- fit on valid: coordinate search (rho, then half-life, then beta, twice), separately per variant
    fits = {}
    base = vm(0.0, np.inf, 0.1, "none")
    for mode in ("hist", "flat", "lag"):
        rho, h, beta = 0.2, 30.0, 0.1
        best = vm(rho, h, beta, mode)
        for _ in range(2):
            for r in RHOS:
                v = vm(r, h, beta, mode)
                if v > best: best, rho = v, float(r)
            if mode != "flat":
                for hh in HALF:
                    v = vm(rho, hh, beta, mode)
                    if v > best: best, h = v, float(hh)
                for b in BETAS:
                    v = vm(rho, h, b, mode)
                    if v > best: best, beta = v, float(b)
        if best <= base:
            rho = 0.0                                  # the market only switches on if validation says it helps
        fits[mode] = dict(rho=rho, half=h, beta=beta, valid_MRR=100 * max(best, base))
        log(f"  {ds}: {mode} fitted on valid: rho {rho}, half-life {h}, beta {beta}; valid MRR "
            f"{100 * base:.2f} -> {100 * max(best, base):.2f}")
    diag = float(np.mean([d.excess_demand(tau, supply_vec(d, S(fits['hist']['half'])[t], fits['hist']['beta']))
                          for t, d in dv.items()]))
    # ---- test, once
    rr = {"V0": split_rr(dt, tau, 0.0, S(np.inf), 0.1, "none")}
    for v, mode in (("M_hist", "hist"), ("M_flat", "flat"), ("M_hist_lag", "lag")):
        f = fits[mode]
        rr[v] = split_rr(dt, tau, f["rho"], S(f["half"]), f["beta"], mode)
    res = dict(dataset=ds, tau=tau, fits=fits, valid_MRR_V0=100 * base, valid_excess_demand=diag,
               n_test=int(len(rr["V0"])), test_MRR={k: float(100 * v.mean()) for k, v in rr.items()},
               minutes=(time.time() - t0) / 60)
    res["paired"] = {f"{a}-V0": paired_boot(rr[a], rr["V0"]) for a in ("M_hist", "M_flat", "M_hist_lag")}
    gain = res["paired"]["M_hist-V0"]
    lag = res["paired"]["M_hist_lag-V0"][0]
    res["pass"] = bool(gain[0] >= 0.3 and gain[2] < 0.01)
    res["lag_keeps_half"] = bool(gain[0] > 0 and lag >= 0.5 * gain[0])
    store.save_npz(f"arrays/{ds}_test_rr.npz", **{k: v.astype(np.float32) for k, v in rr.items()})
    store.save_json(rel, res)
    log(f"  {ds} test MRR: " + ", ".join(f"{k} {v:.2f}" for k, v in res["test_MRR"].items())
        + f"; M_hist - V0 {gain[0]:+.2f} (p {gain[2]:.3g}); {res['minutes']:.1f} min")
    return res


def report(results):
    L = ["# Market-clearing answer prices: results", "",
         "Test MRR x100 (answers outside the ensemble's candidate set count 0, so V0 is the ensemble without its "
         "newcomer layer). Every parameter was fitted on valid; test was scored once.", "",
         "| dataset | V0 ensemble | M_hist | M_flat | M_hist_lag | M_hist − V0 (95% CI, p) | lag keeps ≥ half | pass |",
         "|---|---|---|---|---|---|---|---|"]
    for ds, r in results.items():
        m, g = r["test_MRR"], r["paired"]["M_hist-V0"]
        L.append(f"| {ds} | {m['V0']:.2f} | {m['M_hist']:.2f} | {m['M_flat']:.2f} | {m['M_hist_lag']:.2f} | "
                 f"{g[0]:+.2f} [{g[1][0]:+.2f}, {g[1][1]:+.2f}] p={g[2]:.3g} | "
                 f"{'yes' if r['lag_keeps_half'] else 'no'} | {'PASS' if r['pass'] else 'fail'} |")
    n_pass = sum(r["pass"] for r in results.values())
    n_lag = sum(r["pass"] and r["lag_keeps_half"] for r in results.values())
    L += ["", f"**Kill test (run log #130):** M_hist − V0 ≥ +0.3 with p < 0.01 on {n_pass} of {len(results)} datasets "
          f"(needs ≥ 3); strictly online lag keeps ≥ half the gain on {n_lag} of them. Verdict: "
          + ("PASS" if n_pass >= 3 and n_lag >= 3 else "FAIL"), "",
          "## Fitted on valid", "",
          "| dataset | τ | excess demand (valid) | hist: ρ, half-life, β | flat: ρ | lag: ρ, half-life, β |", "|---|---|---|---|---|---|"]
    for ds, r in results.items():
        f = r["fits"]
        L.append(f"| {ds} | {r['tau']} | {r['valid_excess_demand']:.3f} | {f['hist']['rho']}, {f['hist']['half']}, "
                 f"{f['hist']['beta']} | {f['flat']['rho']} | {f['lag']['rho']}, {f['lag']['half']}, {f['lag']['beta']} |")
    return "\n".join(L) + "\n"
