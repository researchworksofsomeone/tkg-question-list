"""Joint decoding of one day's questions (run log #159). Question-list setting. Real ICEWS14, train and valid only.
usage: joint.py ARM SEED OUT    ARM in indep | twin | both | pair | pairp (run log #160) | indepR | full (run log #161)"""
import sys; sys.path.insert(0, "experiments/one_row_and_small_network")
ARM = sys.argv[1]; sys.argv = [sys.argv[0]] + sys.argv[2:]
from pilot import *
z = np.load("work/fs/qset14.npz"); A, G = torch.from_numpy(np.log1p(z["A"])), torch.from_numpy(np.log1p(z["G"]))
groups = []; i = 0                                          # one group = one day, one direction
while i < n2:
    j = i
    while j < n2 and Q[j, 3] == Q[i, 3] and (Q[j, 1] >= NR) == (Q[i, 1] >= NR): j += 1
    q = Q[i:j]; _, first, back = np.unique(q[:, 0] * 2 * NR + q[:, 1], return_index=True, return_inverse=True)
    groups.append((i, j, i + np.sort(first), np.argsort(np.argsort(first))[back.ravel()])); i = j
for i, j, u, b in groups[:50] + groups[-20:]: assert (Q[u[b]][:, [0, 1, 3]] == Q[i:j][:, [0, 1, 3]]).all() and len(set(Q[i:j, 1] >= NR)) == 1
PM, RS = ARM.startswith("pair") or ARM == "full", ARM in ("indepR", "full")
if RS:                                                      # past asking rate of (entity, relation), two decays, strictly before t
    RATE = {}; cur = torch.zeros(2, NE, 2 * NR); dec = torch.tensor([.9, .99])[:, None, None]; last = 0; new = None
    for gi, (i, j, u, b) in enumerate(groups):
        t = int(Q[i, 3])
        if gi == 0 or t != int(Q[groups[gi - 1][0], 3]):
            if new is not None: cur = cur + (1 - dec) * new
            cur = cur * dec ** (t - last - (gi > 0)) if t - last > 1 else cur * dec
            last = t; new = torch.zeros(NE, 2 * NR); nz = (cur[1] > 1e-3).nonzero(); RATE[t] = (nz[:, 0], nz[:, 1], cur[:, nz[:, 0], nz[:, 1]].clone())
        new[torch.from_numpy(Q[u, 0]), torch.from_numpy(Q[u, 1])] = 1
if PM:                                 # strict history of each asked row (s, r): how often, how recently; and of s alone
    RF = np.zeros((n2, 5), np.float32); c1, l1, c2, l2, c3 = {}, {}, {}, {}, {}
    for i, j, u, b in groups:
        t, d = Q[i, 3], Q[i, 1] >= NR                        # every counter is per direction, so the other direction's list of the same day stays hidden
        for k in range(i, j):
            s_, r_ = Q[k, 0], Q[k, 1]; RF[k] = np.log1p(c1.get((s_, r_), 0)), np.log1p(t - l1.get((s_, r_), -400)), np.log1p(c2.get((s_, d), 0)), np.log1p(t - l2.get((s_, d), -400)), np.log1p(c3.get(r_, 0))
        for k in u:
            s_, r_ = Q[k, 0], Q[k, 1]; c1[s_, r_] = c1.get((s_, r_), 0) + 1; l1[s_, r_] = t; c2[s_, d] = c2.get((s_, d), 0) + 1; l2[s_, d] = t; c3[r_] = c3.get(r_, 0) + 1
    RF = torch.from_numpy(RF)
class Net(nn.Module):
    def __init__(s, k=16):
        super().__init__(); s.re = nn.Embedding(2 * NR, k); s.h = nn.Sequential(nn.Linear(9 + k, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)); s.g = nn.Linear(k, 4)
        E = lambda std, d=k: nn.init.normal_(nn.Embedding(2 * NR, d).weight, std=std)
        s.qa, s.qb, s.qc = [nn.Parameter(E(*x)) for x in ((1.,), (.1,), (0., 1))]
        s.ta, s.tb, s.tc = [nn.Parameter(E(*x)) for x in ((1.,), (.0,), (0., 1))]                 # twin strength: zero at the start
        s.wa, s.wb, s.va, s.vb = [nn.Parameter(E(x)) for x in (.3, .0, .3, .0)]; s.w0 = nn.Parameter(torch.zeros(4))
        if RS: s.ka, s.kb = nn.Parameter(E(.3)), nn.Parameter(torch.zeros(2, 2 * NR, k))
        if PM: s.pm = nn.Sequential(nn.Linear(2 * k + 5 + 6 + (ARM != 'pair'), 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)); nn.init.zeros_(s.pm[4].weight)
    def forward(s, u):
        q = QT[u]; m = len(q); S, R = q[:, 0], q[:, 1]; t, d = int(q[0, 3]), int(q[0, 1] >= NR)
        row, pos, _ = pairs(u); re = s.re(R); o = HO[pos]; pp = POP[t].expand(m, -1); g = s.g(re)
        I, J = torch.where(S[:, None] != S[None]); same = torch.zeros(m, NE).index_put((I, S[J]), (R[I] == R[J]).float(), accumulate=True)
        X = torch.stack([A[t, d].expand(m, -1), G[t, d].expand(m, -1), same], 2)
        b = F.softplus(g[:, :1]) * pp + torch.einsum("bef,bf->be", X, g[:, 1:])
        b = b.index_put((I, S[J]), (s.qa[R[I]] * s.qb[R[J]]).sum(1) + s.qc[R[J], 0], accumulate=True)
        b = b.index_put((row, o), s.h(torch.cat([HF[pos], pp[row, o][:, None], X[row, o], re[row]], 1)).squeeze(1), accumulate=True)
        if RS:
            e, r2, v = RATE[t]; k = (r2 >= NR) == bool(d); e, r2, v = e[k], r2[k], v[:, k]
            for c in range(2): b = b - torch.zeros(NE, s.ka.shape[1]).index_add(0, e, v[c][:, None] * s.kb[c][r2]).matmul(s.ka[R].T).T
        if ARM.startswith("indep"): return b
        if PM:                            # evidence for candidate s_j of question i from asked row j
            at = torch.full((m, NE), -1, dtype=torch.long); at[row, o] = pos; k = at[J, S[I]]; hv = torch.where(k[:, None] >= 0, HF[k.clamp(min=0)], torch.zeros(1))
            f = [re[I], re[J], RF[torch.from_numpy(u)][J], hv, (k >= 0).float()[:, None]]
            if ARM == "full":
                W = s.wa[R] @ s.wb[R].T + s.w0[0] + s.w0[1] * (R[:, None] == R[None]); V = s.va[R] @ s.vb[R].T + s.w0[2]
                W = torch.where(S[:, None] == S[None], V, W) * (1 - torch.eye(m)); y = b
                for _ in range(2): p = F.softmax(y, 1); y = (b + W @ p).index_put((I, S[J]), s.pm(torch.cat(f + [torch.log(p[J, S[I]] + 1e-6)[:, None]], 1)).squeeze(1), accumulate=True)
                return y
            if ARM == "pairp": f.append(torch.log(F.softmax(b, 1)[J, S[I]] + 1e-6)[:, None])
            return b.index_put((I, S[J]), s.pm(torch.cat(f, 1)).squeeze(1), accumulate=True)
        th = (s.ta[R] @ s.tb[R].T); th = (th + th.T + s.tc[R] + s.tc[R].T).clamp(-6, 6)               # symmetric factor
        W = s.wa[R] @ s.wb[R].T + s.w0[0] + s.w0[1] * (R[:, None] == R[None]); V = s.va[R] @ s.vb[R].T + s.w0[2]
        W = torch.where(S[:, None] == S[None], V, W) * (1 - torch.eye(m)); off = (S[:, None] != S[None]).float()
        M = torch.zeros(m, m); y = b                                                                  # M[i, j]: message j -> i, at candidate s_j
        for _ in range(2):
            p = F.softmax(y, 1); pij = p[:, S].T                                                      # pij[i, j] = P(a_j = s_i)
            e = torch.exp(-M.T); cav = pij * e / (1 - pij + pij * e)                                  # leave out what i told j
            M = torch.log1p(torch.expm1(th) * cav.clamp(0, 1 - 1e-6)) * off
            y = b.index_add(1, S, M)
            if ARM == "both": y = y + W @ p
        return y
def valid(N):
    rr = np.zeros(n2 - n1)
    with torch.no_grad():
        for i, j, u, bk in groups:
            if i < n1: continue
            Y = N(u).numpy()
            for k in range(i, j):
                s, r, o, t = Q[k]; x = Y[bk[k - i]]; f = truth[(s, r, t)]; v = x[o]
                rr[k - n1] = 1 / (1 + (x > v).sum() - (x[f] > v).sum() + ((x == v).sum() - (x[f] == v).sum()) / 2)
    return rr
if __name__ == "__main__":
    seed(40); N = Net(); opt = torch.optim.Adam(N.parameters(), lr=2e-3); T = [g for g in groups if g[0] < n1]; assert all(g[1] <= n1 for g in T)
    best = (-1, 0, None); hist = []
    for ep in range(1, 16):
        L = 0; c = 0
        for x in np.random.permutation(len(T)):
            i, j, u, bk = T[x]; y = N(u); l = F.cross_entropy(y[torch.from_numpy(bk)], QT[i:j, 2]); l.backward(); nn.utils.clip_grad_norm_(N.parameters(), 5.); opt.step(); opt.zero_grad(); L += l.item() * (j - i); c += j - i
        rr = valid(N); m = 100 * rr.mean(); hist.append(round(m, 2)); log(ARM, "ep", ep, "loss %.3f" % (L / c), "val %.2f" % m)
        if m > best[0]: best = (m, ep, copy.deepcopy(N.state_dict())); np.save(OUT + ".rr.npy", rr); torch.save(best[2], OUT + ".pt")
        if ep - best[1] >= 3: break
    RES[ARM] = dict(valid=best[0], epoch=best[1], hist=hist); save(); log("==", ARM, "valid %.2f" % best[0])
