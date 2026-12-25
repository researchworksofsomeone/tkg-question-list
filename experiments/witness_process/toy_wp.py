"""TOY (synthetic only) checks of the witness process.
A. Well-specified: data drawn from the process itself with known parameters -> parameter recovery,
   level-share calibration (incl. small streams, where Good-Turing failed), self-simulated per-level MRR.
B. Misspecified: the hierarchical-CRP generator of toy_wel.py (exchangeable and recency-driven).
Every prediction uses parameters fitted on the training prefix only."""
import numpy as np, sys, json, time
from collections import defaultdict
sys.path.insert(0, "experiments/witness_process")
from wp import History, FitSet, fit, filtered_rr, LEVELS
from toy_wel import generate as crp_generate

TRUE = dict(gamma=0.7, theta=np.array([3.0, 2.0, 1.5, 0.8]), d=np.array([0.6, 0.6, 0.3, 0.4]))


def gen_process(seed, N=300, R=6, T=180, act=0.12):
    rng = np.random.default_rng(seed)
    H = History(N); facts = []
    relprof = rng.dirichlet(np.ones(R) * 0.5, size=N)
    for t in range(T):
        new = []
        for s in np.nonzero(rng.random(N) < act)[0]:
            s = int(s); r = int(rng.choice(R, p=relprof[s]))
            p, _ = H.distribution(s, r, t, TRUE); p[s] = 0; p /= p.sum()
            o = int(rng.choice(N, p=p)); new.append((s, r, o, t))
        H.add(new); facts += new
    return np.array(facts, int), N, R


def evaluate(F, N, n_fit_max=6000, n_sim=20, seed=0):
    rng = np.random.default_rng(seed)
    T = F[:, 3].max() + 1; t_fit, t_test = int(T * 0.3), int(T * 0.6)
    truth = defaultdict(set)
    for s, r, o, t in F.tolist():
        truth[(s, r, t)].add(o)
    H = History(N); stats = []
    for t in range(t_test):
        Ft = F[F[:, 3] == t]
        if t >= t_fit:
            for s, r, o, _ in Ft.tolist():
                stats.append(H.query_stats(s, r, t, o))
        H.add(Ft.tolist())
    if len(stats) > n_fit_max:
        stats = [stats[i] for i in rng.choice(len(stats), n_fit_max, replace=False)]
    P, nll = fit(FitSet(stats, N))
    # test: predicted level shares, self-simulated per-level RR, actual RR
    pred_share, act_lev, rr_wp, rr_freq, sim = [], [], [], [], defaultdict(list)
    nstream = []
    for t in range(t_test, T):
        Ft = F[F[:, 3] == t]
        for s, r, o, _ in Ft.tolist():
            p, lev = H.distribution(s, r, t, P)
            p[s] = 0
            pred_share.append(np.bincount(lev, p, 5) / p.sum())
            act_lev.append(lev[o]); filt = truth[(s, r, t)] - {o}
            rr_wp.append(filtered_rr(p, o, filt))
            f = np.zeros(N) + 1e-9 * np.array([len(H.cont.get(r, {}).get(x, ())) for x in range(N)])
            for oo, v in H.s3.get((s, r), {}).items():
                f[oo] += len(v)
            rr_freq.append(filtered_rr(f, o, filt))
            nstream.append(sum(len(v) for v in H.s3.get((s, r), {}).values()))
            q = p / p.sum()
            for o2 in rng.choice(N, n_sim, p=q):        # model-as-world: no test labels used
                sim[int(lev[o2])].append(filtered_rr(p, int(o2), set()))
        H.add(Ft.tolist())
    pred_share = np.array(pred_share); act_lev = np.array(act_lev); rr_wp = np.array(rr_wp); nstream = np.array(nstream)
    out = dict(fitted=dict(gamma=P["gamma"], theta=np.round(P["theta"], 2).tolist(), d=np.round(P["d"], 2).tolist()),
               n_test=len(act_lev), share={}, bins={}, level_MRR={})
    for k, name in enumerate(LEVELS):
        out["share"][name] = (round(float(pred_share[:, k].mean()), 3), round(float((act_lev == k).mean()), 3))
        m = act_lev == k
        if m.sum() > 20:
            out["level_MRR"][name] = (round(100 * float(np.mean(sim[k])), 1) if sim[k] else None, round(100 * float(rr_wp[m].mean()), 1), int(m.sum()))
    for lo, hi in ((1, 3), (3, 10), (10, 30), (30, 10**9)):
        m = (nstream >= lo) & (nstream < hi)
        if m.sum() > 30:
            out["bins"][f"n[{lo},{hi})"] = (int(m.sum()), round(float(pred_share[m, 0].mean()), 3), round(float((act_lev[m] == 0).mean()), 3))
    out["MRR"] = dict(WP=round(100 * rr_wp.mean(), 2), stream_freq=round(100 * np.mean(rr_freq), 2),
                      predicted_selfsim=round(100 * float(np.mean(np.concatenate([np.array(v) for v in sim.values()]))), 2))
    return out


if __name__ == "__main__":
    res = []
    for seed in (0, 1):
        t0 = time.time(); F, N, R = gen_process(seed)
        o = evaluate(F, N); o.update(case="A well-specified", seed=seed, sec=round(time.time() - t0, 1)); print(json.dumps(o)); res.append(o)
    for rec in (0.0, 1.0):
        for seed in (0, 1):
            t0 = time.time(); F, N, R = crp_generate(seed, recency=rec)
            o = evaluate(F, N); o.update(case=f"B CRP recency={rec}", seed=seed, sec=round(time.time() - t0, 1)); print(json.dumps(o)); res.append(o)
    json.dump(res, open("experiments/witness_process/toy_wp_result.json", "w"), indent=1)
