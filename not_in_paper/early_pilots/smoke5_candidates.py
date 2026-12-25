# Smoke 5: toy checks of candidate 2 (witness rank) and candidate 7 (tropical bottleneck law). CPU, about a minute.
import json, math, os, warnings
import numpy as np
from scipy.stats import spearmanr
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)
out = {}

# ---------- Candidate 2: equal coverage, different rank. Patterns = nonzero vectors of F_2^10 (N = 1023),
# outcome f(p) = <w, p> mod 2 (so f(p+q) = f(p)+f(q): the closure is the linear span, a true matroid).
k, n = 10, 15
allp = np.array([[(i >> j) & 1 for j in range(k)] for i in range(1, 2 ** k)], dtype=np.int64)
N = len(allp)


def gf2_rank_solve(A, b):
    """Gaussian elimination over F_2; returns (rank, predictor for vectors in the row span, None outside)."""
    M = np.concatenate([A, b[:, None]], 1) % 2
    piv, r = [], 0
    for c in range(k):
        rows = np.flatnonzero(M[r:, c]) + r
        if len(rows) == 0:
            continue
        M[[r, rows[0]]] = M[[rows[0], r]]
        for i in range(len(M)):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        piv.append(c)
        r += 1
        if r == len(M):
            break
    B, y = M[:r, :k], M[:r, k]

    def predict(P):
        res = np.full(len(P), -1)
        for t, p in enumerate(P):
            v, acc = p.copy(), 0
            for i, c in enumerate(piv):
                if v[c]:
                    v ^= B[i]
                    acc ^= y[i]
            if not v.any():
                res[t] = acc
        return res
    return r, predict


rows = []
for r_target in [4, 6, 8, 10]:
    acc_cl, acc_mlp, derivable = [], [], []
    for rep in range(20):
        w = rng.integers(0, 2, k)
        while not w.any():
            w = rng.integers(0, 2, k)
        while True:
            basis = rng.integers(0, 2, (r_target, k))
            if gf2_rank_solve(basis.copy(), np.zeros(r_target, dtype=np.int64))[0] == r_target:
                break
        coef = np.array([[(i >> j) & 1 for j in range(r_target)] for i in range(1, 2 ** r_target)])
        sub = (coef @ basis) % 2
        while True:
            S = sub[rng.choice(len(sub), n, replace=False)]
            if gf2_rank_solve(S.copy(), np.zeros(n, dtype=np.int64))[0] == r_target:
                break
        yS, yall = (S @ w) % 2, (allp @ w) % 2
        r, pred = gf2_rank_solve(S.copy(), yS.copy())
        p = pred(allp)
        derivable.append(float((p >= 0).mean()))
        acc_cl.append(float(np.where(p >= 0, p == yall, 0.5).mean()))
        if len(np.unique(yS)) < 2:
            acc_mlp.append(float((yall == yS[0]).mean()))
        else:
            m = MLPClassifier((256, 256), max_iter=3000, random_state=rep, alpha=1e-5).fit(S, yS)
            acc_mlp.append(float((m.predict(allp) == yall).mean()))
    rows.append(dict(rank=r_target, flat_coverage=n / N, derivable=float(np.mean(derivable)),
                     pred_derivable=(2 ** r_target - 1) / N, acc_closure_learner=float(np.mean(acc_cl)),
                     acc_mlp=float(np.mean(acc_mlp)), acc_mlp_sd=float(np.std(acc_mlp))))
out["witness_rank_F2"] = rows

# ---------- Candidate 7: bottleneck (min-max) law for the data a query needs.
# A query has 3 levels; level G needs k_G sub-patterns, all seen. It is covered when any level is complete.
mu = rng.pareto(1.0, 4000) + 1
mu = 1 / mu
mu /= mu.sum()                                                       # heavy-tailed pattern masses
Q = 3000
exact, trop, mean_pred = [], [], []
for q in range(Q):
    levels = [mu[rng.choice(len(mu), kk, replace=False)] for kk in (6, 3, 1)]
    levels[2] = levels[2] * 0 + mu[rng.integers(0, len(mu))] * rng.uniform(0.01, 100)  # coarse level: arbitrary scale
    levels[2] = np.minimum(levels[2], 0.5)

    def p_cov(nn):
        return 1 - np.prod([1 - np.prod(1 - np.exp(-nn * l)) for l in levels])
    lo, hi = 1e-3, 1e15
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if p_cov(mid) < 0.5 else (lo, mid)
    exact.append(hi)
    trop.append(min(1 / l.min() for l in levels))                      # exp(min_G max_p (-log mu_p))
    mean_pred.append(1 / np.mean(np.concatenate(levels)))              # frequency-count predictor of the first theory
exact, trop, mean_pred = map(np.array, (exact, trop, mean_pred))
ratio = exact / trop
out["tropical_bottleneck"] = dict(queries=Q, spearman_tropical=float(spearmanr(exact, trop)[0]),
                                  spearman_mean_frequency=float(spearmanr(exact, mean_pred)[0]),
                                  ratio_min=float(ratio.min()), ratio_median=float(np.median(ratio)), ratio_max=float(ratio.max()),
                                  log10_rmse_tropical=float(np.sqrt(np.mean(np.log10(ratio) ** 2))),
                                  log10_rmse_mean_frequency=float(np.sqrt(np.mean(np.log10(exact / mean_pred) ** 2))))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke5_candidates_result.json"), "w"), indent=1)
for r in rows:
    print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()})
print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in out["tropical_bottleneck"].items()})
