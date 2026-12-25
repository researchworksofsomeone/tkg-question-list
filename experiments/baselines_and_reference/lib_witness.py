# ------------------------------------------------------------------------------------------- witness levels (#78)
# Witness level of a test question (s, r, o, t), from the history strictly before t:
#   3 the triple (s, r, o) was seen | 2 the pair (s, o) was seen with another relation | 1 o is two hops from s
#   0 o was seen but is farther | -1 o was never seen before t
WITNESS_LEVELS = [(3, "W3 same triple seen"), (2, "W2 pair seen, other relation"), (1, "W1 two hops"),
                  (0, "W0 farther"), (-1, "Wn entity never seen")]


def witness_levels(M, Q, log, batch=2000):
    import scipy.sparse as _sp
    lev = np.full(len(Q), -9, np.int8)
    times = np.unique(Q[:, 3])
    t0 = time.time()
    for j, t in enumerate(times):
        E = M.C[:M.tst[t]]
        A = _sp.csr_matrix((np.ones(len(E), np.float32), (E[:, 0], E[:, 2])), shape=(M.NE, M.NE))
        A.sum_duplicates(); A.data[:] = 1
        seen = np.zeros(M.NE, bool); seen[E[:, 0]] = True; seen[E[:, 2]] = True
        idx = np.where(Q[:, 3] == t)[0]
        for b in range(0, len(idx), batch):
            ii = idx[b:b + batch]
            R = A[Q[ii, 0]] @ A
            two = np.asarray(R[np.arange(len(ii)), Q[ii, 2]]).ravel() > 0
            for k, i in enumerate(ii):
                s, r, o = int(Q[i, 0]), int(Q[i, 1]), int(Q[i, 2])
                h = M.A[M.starts[s]:M.starts[s + 1]]
                h = h[:np.searchsorted(h[:, 3], t)]
                m = h[:, 2] == o
                lev[i] = 3 if (h[m, 1] == r).any() else 2 if m.any() else 1 if two[k] else 0 if seen[o] else -1
        if (j + 1) % 50 == 0:
            log(f"    witness levels: {j + 1}/{len(times)} time steps ({(time.time() - t0) / 60:.1f} min)")
    assert (lev != -9).all()
    return lev
