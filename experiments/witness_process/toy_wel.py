"""TOY (synthetic) check of the witness escape ladder: code paths, the Good-Turing answerability law under
exchangeable and recency-driven streams, and WEL ranking against stream-frequency and recency rules.
Synthetic only (a hierarchical CRP event generator); no real data."""
import numpy as np, time, sys, json
from collections import defaultdict
sys.path.insert(0, "experiments/witness_process")
from wel import WEL, filtered_rr

def generate(seed, N=400, R=8, T=240, recency=0.0, theta_s=3.0, theta_sr=1.5, act=0.15):
    rng = np.random.default_rng(seed)
    g = 1.0 / np.arange(1, N + 1) ** 1.1; g /= g.sum(); g = rng.permutation(g)
    part = defaultdict(lambda: defaultdict(list))     # s -> o -> times (partner CRP tables)
    strm = defaultdict(lambda: defaultdict(list))     # (s,r) -> o -> times
    relprof = rng.dirichlet(np.ones(R) * 0.5, size=N)
    facts = []
    def crp_draw(tables, theta, t, base_draw):
        if tables:
            objs = list(tables)
            w = np.array([sum((t - np.array(v, float) + 1) ** (-recency)) if recency else len(v) for v in tables.values()])
            tot = w.sum()
            if rng.random() < tot / (tot + theta):
                return objs[rng.choice(len(objs), p=w / tot)]
        return base_draw()
    for t in range(T):
        for s in np.nonzero(rng.random(N) < act)[0]:
            s = int(s); r = int(rng.choice(R, p=relprof[s]))
            def from_partner():
                return crp_draw(part[s], theta_s, t, lambda: int(rng.choice(N, p=g)))
            o = crp_draw(strm[(s, r)], theta_sr, t, from_partner)
            if o == s:
                continue
            strm[(s, r)][o].append(t); part[s][o].append(t)
            facts.append((s, r, o, t))
    return np.array(facts, int), N, R

def run(seed, recency, gamma=1.0, escape="wb"):
    F, N, R = generate(seed, recency=recency)
    T = F[:, 3].max() + 1
    t_test = int(T * 0.6)
    W = WEL(N, R, gamma=gamma, escape=escape)
    truth = defaultdict(set)
    for s, r, o, t in F.tolist():
        truth[(s, r, t)].add(o)
    gt_pred, w3_act, nbin = [], [], []
    rr = defaultdict(list)
    for t in range(T):
        Ft = F[F[:, 3] == t]
        if t >= t_test:
            for s, r, o, _ in Ft.tolist():
                M = W.missing_mass_gt(s, r)
                d3 = W.s3.get((s, r), {})
                n = sum(len(v) for v in d3.values())
                gt_pred.append(M); w3_act.append(o in d3); nbin.append(n)
                lp, lev, info = W.logprob(s, r, t)
                filt = truth[(s, r, t)] - {o}
                rr["WEL"].append(filtered_rr(lp, o, filt))
                # stream frequency (strict recurrency, lambda=0) then global relation popularity
                f = np.zeros(N); f += 1e-6 * W.relc[r]
                for oo, v in d3.items():
                    f[oo] += len(v)
                rr["stream freq"].append(filtered_rr(f, o, filt))
                rec = np.zeros(N) + 1e-9 * W.relc[r]
                for oo, v in d3.items():
                    rec[oo] += 1.0 + 1.0 / (t - max(v))
                rr["stream recency"].append(filtered_rr(rec, o, filt))
        W.add(Ft)
    gt_pred, w3_act, nbin = map(np.array, (gt_pred, w3_act, nbin))
    out = dict(seed=seed, recency=recency, n_test=len(gt_pred),
               W3_share_actual=float(w3_act.mean()), W3_share_GT=float(1 - gt_pred.mean()),
               bins={})
    for lo, hi in ((0, 1), (1, 3), (3, 10), (10, 30), (30, 10**9)):
        m = (nbin >= lo) & (nbin < hi)
        if m.sum() > 30:
            out["bins"][f"n[{lo},{hi})"] = (int(m.sum()), round(float(1 - gt_pred[m].mean()), 3), round(float(w3_act[m].mean()), 3))
    out["MRR"] = {k: round(100 * float(np.mean(v)), 2) for k, v in rr.items()}
    return out

if __name__ == "__main__":
    res = []
    for rec in (0.0, 1.0):
        for seed in (0, 1):
            t0 = time.time(); o = run(seed, rec); o["sec"] = round(time.time() - t0, 1); res.append(o); print(json.dumps(o))
    json.dump(res, open("experiments/witness_process/toy_wel_result.json", "w"), indent=1)
