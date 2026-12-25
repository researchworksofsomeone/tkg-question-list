"""AUDIT, one test evaluation (run log #164): a small history network with and without the day's same-direction question list.
Chosen on valid, then scored once on test. usage: listtest.py ARM SEED OUT  (env DS, EP, NT, ROWS = last ROWS training questions)"""
import sys; sys.path.insert(0, "experiments/one_row_and_small_network")
ARM = sys.argv[1]; sys.argv = [sys.argv[0]] + sys.argv[2:]
import pilot as P
from pilot import *
f = f"work/fs/qsetT_{P.DS}.npz"; n3 = len(Q)
if not os.path.exists(f):
    A = np.zeros((NT, 2, NE), np.float32); G = np.zeros((NT, 2, NE), np.float32); H = {}; i = 0
    while i < n3:
        t = Q[i, 3]; j = i
        while j < n3 and Q[j, 3] == t: j += 1
        for s, r in {(a, b) for a, b, _, _ in Q[i:j]}:
            d = int(r >= NR); A[t, d, s] += 1
            for o in H.get((s, r), ()): G[t, d, o] += 1     # number of listed (s', r') whose past answers contain o
        for s, r, o, _ in Q[i:j]: H.setdefault((s, r), set()).add(o)
        i = j
    np.savez(f + f".{os.getpid()}.npz", A=A, G=G); os.replace(f + f".{os.getpid()}.npz", f)
z = np.load(f); A, G = np.log1p(z["A"]), np.log1p(z["G"])
if ARM == "prev": A, G = [np.concatenate([np.zeros_like(x[:1]), x[:-1]]) for x in (A, G)]
seen = z["A"] > 0
def feats(q):                                              # [B, NE, F]
    t, d = q[:, 3].numpy(), (q[:, 1] >= NR).numpy().astype(int); L = [A[t, d], G[t, d]]
    if ARM == "bothdir": L += [A[t, 1 - d], G[t, 1 - d]]
    return torch.from_numpy(np.stack(L, 2))
REL = ARM in ("rel", "relprev")
if REL:                                                    # M[t][d]: sparse (entity, relation) pairs asked at t in direction d
    M = {}; uq = np.unique(Q[:, [3, 0, 1]], axis=0); ts = sorted(set(uq[:, 0])); prevt = dict(zip(ts[1:], ts[:-1]))
    for t in ts:
        for d in (0, 1):
            u = uq[(uq[:, 0] == t) & ((uq[:, 2] >= NR) == bool(d))]; M[t, d] = torch.from_numpy(u[:, 1].astype(np.int64)), torch.from_numpy(u[:, 2].astype(np.int64))
    if ARM == "relprev": A, G = [np.concatenate([np.zeros_like(x[:1]), x[:-1]]) for x in (A, G)]; M = {(t, d): M.get((prevt.get(t, -1), d), (torch.zeros(0, dtype=torch.long),) * 2) for t in ts for d in (0, 1)}
nx = {"strict": 0, "same": 2, "prev": 2, "bothdir": 4, "rel": 3, "relprev": 3}[ARM]
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.re = nn.Embedding(2 * NR, 16); s.h = nn.Sequential(nn.Linear(5 + 1 + nx + 16, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        s.g = nn.Linear(16, 1 + nx)
        if REL: s.qa, s.qb, s.qc = nn.Embedding(2 * NR, 16), nn.Embedding(2 * NR, 16), nn.Embedding(2 * NR, 1); nn.init.zeros_(s.qc.weight); nn.init.normal_(s.qb.weight, std=.1)
    def forward(s, q, ix):
        row, pos, _ = pairs(ix); re = s.re(q[:, 1]); o = HO[pos]; pp = POP[q[:, 3]]; fe = [HF[pos], pp[row, o][:, None]]; g = s.g(re); b = F.softplus(g[:, :1]) * pp
        if REL:
            t, d = q[:, 3].tolist(), (q[:, 1] >= NR).int().tolist(); L = [M[x] for x in zip(t, d)]
            e, r2 = torch.cat([x[0] for x in L]), torch.cat([x[1] for x in L]); w = torch.repeat_interleave(torch.arange(len(L)), torch.tensor([len(x[0]) for x in L]))
            m = e != q[w, 0]; e, r2, w = e[m], r2[m], w[m]                     # the question itself is not evidence
            S = torch.zeros(len(L), NE).index_put((w, e), (r2 == q[w, 1]).float(), accumulate=True)
            P = torch.zeros(len(L), NE).index_put((w, e), (s.qb(r2) * s.qa(q[:, 1])[w]).sum(1) + s.qc(r2)[:, 0], accumulate=True)
            X = torch.cat([feats(q), S[..., None]], 2); fe.append(X[row, o]); b = b + torch.einsum("bef,bf->be", X, g[:, 1:]) + P
        elif nx: X = feats(q); fe.append(X[row, o]); b = b + torch.einsum("bef,bf->be", X, g[:, 1:])
        return b.index_put((row, o), s.h(torch.cat(fe + [re[row]], 1)).squeeze(1), accumulate=True)
seed(30); N = Net(); sc = lambda ix: (N(QT[ix], ix), 0.)
b, h = fit(N.parameters(), sc, np.arange(max(0, n1 - int(os.environ.get("ROWS", "0")) if os.environ.get("ROWS") else 0), n1), int(os.environ.get("EP", "25")), 2e-3, val=lambda: evaluate(lambda ix: sc(ix)[0], n1, n2), train=N.train, snap=lambda: copy.deepcopy(N.state_dict()), tag=ARM)
N.load_state_dict(b[2]); torch.save(b[2], OUT + ".pt"); np.save(OUT + ".valid_rr.npy", evaluate(lambda ix: sc(ix)[0], n1, n2)); rr = evaluate(lambda ix: sc(ix)[0], n2, n3); np.save(OUT + ".test_rr.npy", rr)
RES[ARM] = dict(valid=b[0], epoch=b[1], hist=h, test=100 * rr.mean()); save(); log("==", ARM, "valid %.2f test %.2f" % (b[0], 100 * rr.mean()))
