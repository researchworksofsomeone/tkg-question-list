# ------------------------------------------------------------------------------- seed ensemble + newcomer layer (#84)
# Seed ensemble. Each seed's closure learner dumps, for every valid/test question, its candidate entities (the filtered
# entities already removed) and the ranker's score for each. The ensemble ranks the union of the seeds' candidates by a
# combination of per-seed scores. Two combinations are computed; the one with the higher VALID MRR is reported on test:
#   "z": mean over seeds of the per-question z-score (a candidate a seed did not propose gets that seed's minimum - 1);
#   "rank": mean over seeds of -log(rank within the seed's list) (a missing candidate gets rank = list length + 1).
# Newcomer layer. Entities never seen before t (first appearance >= t) are almost never proposed (recall 0.7% on
# ICEWS14), so newcomer answers score 0. The layer appends every unfiltered newcomer with score a + b * [same name group
# as the subject], in the units of the combined score. (a, b) is chosen on VALID MRR from a grid that includes
# a = -inf (layer off), so the layer is used only if validation says it helps.
import time
import numpy as np


def first_seen(D):
    fs = np.full(D["NE"], np.iinfo(np.int64).max, np.int64)
    for a in D["splits"].values():
        np.minimum.at(fs, a[:, 0], a[:, 3]); np.minimum.at(fs, a[:, 2], a[:, 3])
    return fs


def truth_sets(D):
    from collections import defaultdict
    tr = defaultdict(set)
    NR = D["NR"]
    for a in D["splits"].values():
        for s, r, o, t in a:
            tr[(int(s), int(r), int(t))].add(int(o)); tr[(int(o), int(r) + NR, int(t))].add(int(s))
    return tr


def _combine(lists, how):
    """lists: per seed, (cand int32 array, score float32 array) for one question -> (union, combined score)."""
    U = np.unique(np.concatenate([c for c, _ in lists]))
    tot = np.zeros(len(U), np.float64)
    for c, sc in lists:
        pos = np.searchsorted(U, c)
        if how == "z":
            z = (sc - sc.mean()) / (sc.std() + 1e-9)
            v = np.full(len(U), z.min() - 1.0 if len(z) else 0.0)
            v[pos] = z
        else:
            rk = np.empty(len(sc)); rk[np.argsort(-sc, kind="stable")] = np.arange(1, len(sc) + 1)
            v = np.full(len(U), -np.log(len(sc) + 1.0))
            v[pos] = -np.log(rk)
        tot += v
    return U, tot / len(lists)


def _rr(U, sc, o, extra_scores=None, extra_ids=None):
    """Reciprocal rank of o (ties count half). extra = newcomers not in U (unfiltered), with their scores."""
    j = np.searchsorted(U, o)
    if j < len(U) and U[j] == o:
        so = sc[j]
    elif extra_ids is not None and len(extra_ids):
        k = np.where(extra_ids == o)[0]
        if not len(k):
            return 0.0
        so = extra_scores[k[0]]
    else:
        return 0.0
    gt = (sc > so).sum(); eq = (sc == so).sum()
    if extra_scores is not None and len(extra_scores):
        gt += (extra_scores > so).sum(); eq += (extra_scores == so).sum()
    return 1.0 / (1 + gt + (eq - 1) / 2)


def seed_ensemble(D, dumps, grp, log, a_grid=(-6, -5, -4, -3, -2.5, -2, -1.5, -1, -0.5),
                  b_grid=(0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0)):
    """dumps: list over seeds of {valid_cand, valid_cand_score, test_cand, test_cand_score} (same question order).
    Returns summary dict and per-question arrays."""
    t0 = time.time()
    fs = first_seen(D)
    order = np.argsort(fs, kind="stable"); fs_sorted = fs[order]
    truth = truth_sets(D)
    out, arrays = {}, {}
    for split in ("valid", "test"):
        Q = [q[:4] for q in dumps[0][f"{split}_cand"]]
        for d in dumps[1:]:
            if [q[:4] for q in d[f"{split}_cand"]] != Q:
                raise ValueError(f"{split}: the seeds' dumps list different questions or a different order")
        n = len(Q)
        rr = {f"seed{i}": np.zeros(n, np.float32) for i in range(len(dumps))}
        for how in ("z", "rank"):
            rr[how] = np.zeros(n, np.float32)
        comb = {"z": [], "rank": []}
        newc = []
        for i, (s, r, o, t) in enumerate(Q):
            lists = [(d[f"{split}_cand"][i][4], d[f"{split}_cand_score"][i]) for d in dumps]
            for k, (c, sc) in enumerate(lists):
                ordc = np.argsort(c); rr[f"seed{k}"][i] = _rr(c[ordc], sc[ordc], o)
            for how in ("z", "rank"):
                U, sc = _combine(lists, how)
                rr[how][i] = _rr(U, sc, o)
                comb[how].append((U, sc.astype(np.float32)))
            # newcomers at t: first appearance >= t, not filtered, not already a candidate (union is the same for both)
            N = order[np.searchsorted(fs_sorted, t):]
            filt = truth[(s, r, t)] - {o}
            if filt:
                N = N[~np.isin(N, np.fromiter(filt, np.int64, len(filt)))]
            N = N[~np.isin(N, comb["z"][-1][0])]
            newc.append((N.astype(np.int32), (grp[N] == grp[s]).astype(np.int8)))
        res = {k: float(v.mean()) for k, v in rr.items()}
        out[split] = res
        arrays.update({f"{split}_{k}": v for k, v in rr.items()})
        arrays[f"{split}_q"] = np.array(Q, np.int64)
        out[f"_{split}_comb"], out[f"_{split}_newc"] = comb, newc
        log(f"    {split}: " + "  ".join(f"{k} {v:.4f}" for k, v in res.items()) + f"  ({time.time() - t0:.0f}s)")
    best = max(("z", "rank"), key=lambda h: out["valid"][h])
    # newcomer layer: grid on valid, in the units of the chosen combination
    def layer(split, a, b):
        comb, newc, Q = out[f"_{split}_comb"][best], out[f"_{split}_newc"], arrays[f"{split}_q"]
        v = np.zeros(len(Q), np.float32)
        for i in range(len(Q)):
            U, sc = comb[i]; N, m = newc[i]
            v[i] = _rr(U, sc, int(Q[i, 2]), (a + b * m).astype(np.float32), N)
        return v
    grid = {}
    for a in a_grid:
        for b in b_grid:
            grid[(a, b)] = float(layer("valid", a, b).mean())
    a_b = max(grid, key=grid.get)
    use = grid[a_b] > out["valid"][best]
    arrays["test_final"] = layer("test", *a_b) if use else arrays[f"test_{best}"]
    arrays["valid_final"] = layer("valid", *a_b) if use else arrays[f"valid_{best}"]
    summ = dict(valid={k: v for k, v in out["valid"].items()}, test={k: v for k, v in out["test"].items()},
                combination=best, newcomer_layer=dict(used=bool(use), a=a_b[0], b=a_b[1], valid_mrr=grid[a_b],
                                                       valid_grid={f"{a},{b}": v for (a, b), v in grid.items()}),
                final=dict(valid=float(arrays["valid_final"].mean()), test=float(arrays["test_final"].mean())),
                n_seeds=len(dumps), seconds=time.time() - t0)
    return summ, arrays
