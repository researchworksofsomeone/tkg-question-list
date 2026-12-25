# Smoke 4: first toy checks of candidate inventions 1 (generative closure) and 3 (orbit-collision symmetry discovery).
# CPU only, seconds. Writes smoke4_candidates_result.json next to this file.
import itertools, json, math, os
import numpy as np

rng = np.random.default_rng(0)
out = {}

# ---------- Candidate 1: generative closure in a toy world whose patterns are the elements of S_7 (N = 5040)
m = 7
perms = np.array(list(itertools.permutations(range(m))), dtype=np.int8)
N = len(perms)
pw = m ** np.arange(m)
code = {int(c): i for i, c in enumerate(perms @ pw)}


def products(A, B):  # all a∘b as indices
    P = perms[A][:, perms[B]]            # (|A|, |B|, m): a[b[.]]
    P = np.transpose(P, (0, 1, 2)).reshape(-1, m)
    return np.unique(np.fromiter((code[int(c)] for c in P @ pw), dtype=np.int64))


rows = []
for n in [4, 8, 12, 17, 25, 35, 50, 71, 100, 200, 400, 800, 1600]:
    c1, c2, c3 = [], [], []
    for rep in range(20):
        S = np.unique(rng.integers(0, N, n))
        S2 = np.union1d(S, products(S, S))
        c1.append(len(S) / N)
        c2.append(len(S2) / N)
        if n <= 50:
            c3.append(len(np.union1d(S2, products(S2, S))) / N)
    rows.append(dict(n=n, flat=float(np.mean(c1)), depth2=float(np.mean(c2)), depth3=float(np.mean(c3)) if c3 else None,
                     pred_flat=1 - math.exp(-n / N), pred_depth2=1 - math.exp(-(n * n + n) / N),
                     pred_depth3=1 - math.exp(-(n ** 3 + n * n + n) / N)))
out["generative_closure_S7"] = dict(N=N, rows=rows,
                                    n_half_flat=N * math.log(2), n_half_depth2=math.sqrt(N * math.log(2)),
                                    n_half_depth3=(N * math.log(2)) ** (1 / 3))

# ---------- Candidate 3: orbit collisions reveal a symmetry at n ~ sqrt(N), long before coverage (n ~ N)
rows = []
for Nw in [10_000, 100_000, 1_000_000]:
    K = 8
    g = np.arange(Nw).reshape(-1, 2)[:, ::-1].reshape(-1)       # true symmetry: involution pairing 2i <-> 2i+1
    f = np.repeat(rng.integers(0, K, Nw // 2), 2)                # outcome constant on orbits
    perm = rng.permutation(Nw)
    d = np.empty(Nw, dtype=np.int64)                              # decoy involution: random pairing, not a symmetry
    d[perm[0::2]], d[perm[1::2]] = perm[1::2], perm[0::2]
    for mult in [0.5, 1, 2, 4, 8]:
        n = int(mult * math.sqrt(Nw))
        coll, agree_true, agree_decoy, coll_decoy, detect = [], [], [], [], []
        for rep in range(200):
            S = rng.integers(0, Nw, n)
            seen = np.zeros(Nw, bool)
            seen[S] = True
            U = np.flatnonzero(seen)
            ct = seen[g[U]]
            cd = seen[d[U]]
            a_t = int((f[U[ct]] == f[g[U[ct]]]).sum()) // 2
            n_t = int(ct.sum()) // 2
            a_d = int((f[U[cd]] == f[d[U[cd]]]).sum()) // 2
            n_d = int(cd.sum()) // 2
            coll.append(n_t)
            coll_decoy.append(n_d)
            agree_true.append(a_t)
            agree_decoy.append(a_d)
            # decision rule: accept a candidate if it has >= 3 collisions and all of them agree
            detect.append((n_t >= 3 and a_t == n_t, n_d >= 3 and a_d == n_d))
        det = np.array(detect)
        rows.append(dict(N=Nw, n=n, n_over_sqrtN=mult, coverage=float(1 - math.exp(-n / Nw)),
                         collisions=float(np.mean(coll)), pred_collisions=n * n / (2 * Nw),
                         p_accept_true=float(det[:, 0].mean()), p_accept_decoy=float(det[:, 1].mean()),
                         pred_accept_true=float(1 - sum(math.exp(-n * n / (2 * Nw)) * (n * n / (2 * Nw)) ** j / math.factorial(j) for j in range(3)))))
out["orbit_collision"] = rows

p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke4_candidates_result.json")
json.dump(out, open(p, "w"), indent=1)
for r in out["generative_closure_S7"]["rows"]:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
for r in out["orbit_collision"]:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
