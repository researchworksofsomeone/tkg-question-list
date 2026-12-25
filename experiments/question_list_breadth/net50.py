"""The small network of joint.py (arm indep = the day's list, arm strict = no list input) on sparse features from feat.cpp.
Entities with no feature on a step all score 0 and are counted, not stored, so the softmax and the ranks are over all entities.
usage: net.py SET ARM SEED [CHECKPOINT to score only]"""
import sys, os, time, json, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("NT", "1"))); DS, ARM, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]); LIST = ARM == "indep"; assert ARM in ("indep", "strict")
NE, NR = np.fromfile(DS + ".fbin", np.int32, 3)[1:]; NE, NR = int(NE), int(NR); B = np.memmap(DS + ".feat", np.uint8, "r"); t0 = time.time(); log = lambda *a: print("[%5.1fm]" % ((time.time() - t0) / 60), *a, flush=True)
STEPS, p = [], 0
while p < len(B):
    h = np.frombuffer(B, np.int32, 9, p); d, sp, nU, q0, q1, r0, r1, p0, p1 = map(int, h); STEPS.append((d, sp, nU, (q0, q1), (r0, r1), (p0, p1), p + 36)); p += 36 + 4 * (nU * 6 + 3 * (q0 + q1) + 2 * (r0 + r1) + 6 * (p0 + p1))
def load(st, k):
    d, sp, nU, q, r, pn, p = st; g = lambda ty, n, off: torch.from_numpy(np.frombuffer(B, ty, n, off).copy()); p += 4 * nU
    pop, A, G = g(np.float32, nU, p), g(np.float32, nU, p + 4 * nU * (1 + k)), g(np.float32, nU, p + 4 * nU * (3 + k)); p += 20 * nU
    if k: p += 4 * (3 * q[0] + 2 * r[0] + 6 * pn[0])
    Qs = g(np.int32, 3 * q[k], p).view(-1, 3).long(); p += 12 * q[k]; pi = g(np.int32, pn[k], p).long(); p += 4 * pn[k]; pf = g(np.float32, 5 * pn[k], p).view(-1, 5); p += 20 * pn[k]
    return pop, A, G, Qs, pi, pf, g(np.int32, 2 * r[k], p).view(-1, 2).long()
class Net(nn.Module):
    def __init__(s, k=16):
        super().__init__(); s.re = nn.Embedding(2 * NR, k); s.h = nn.Sequential(nn.Linear(9 + k, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)); s.g = nn.Linear(k, 4)
        E = lambda std, d=k: nn.init.normal_(nn.Embedding(2 * NR, d).weight, std=std); s.qa, s.qb, s.qc = [nn.Parameter(E(*x)) for x in ((1.,), (.1,), (0., 1))]
    def forward(s, pop, A, G, Q, pi, pf, a, b):     # queries a..b, scores over the step's stored entities
        S, R = Q[a:b, 0], Q[a:b, 1]; SJ, RJ = Q[:, 0], Q[:, 1]; c = torch.cat([torch.zeros(1, dtype=torch.long), Q[:, 2].cumsum(0)]); w = slice(int(c[a]), int(c[b])); m = b - a
        row = torch.repeat_interleave(torch.arange(m), Q[a:b, 2]); o, f = pi[w], pf[w]; re = s.re(R); g = s.g(re); y = F.softplus(g[:, :1]) * pop[None]
        if LIST:
            off = (S[:, None] != SJ[None]).float(); same = torch.zeros(m, len(pop)).index_add_(1, SJ, off * (R[:, None] == RJ[None]))
            y = y + g[:, 1:2] * A[None] + g[:, 2:3] * G[None] + g[:, 3:4] * same; y = y.index_add(1, SJ, off * (s.qa[R] @ s.qb[RJ].T + s.qc[RJ].T)); X = torch.stack([A[o], G[o], same[row, o]], 1)
        else: X = torch.zeros(len(o), 3)
        return y.index_put((row, o), s.h(torch.cat([f, pop[o][:, None], X, re[row]], 1)).squeeze(1), accumulate=True)
EXTRA = {}; LASTTR = max(st[0] for st in STEPS if st[1] == 0)
if os.path.exists(DS + ".drop"):          # rows removed from the data are true answers: they leave the ranking, both directions
    for d, s_, r_, o_ in np.fromfile(DS + ".drop", np.int32).reshape(-1, 4).tolist():
        if d > LASTTR: EXTRA.setdefault((d, s_, r_), []).append(o_); EXTRA.setdefault((d, o_, r_ + NR), []).append(s_)
def parts(Q, k=300): return [(a, min(a + k, len(Q))) for a in range(0, len(Q), k)]
def score(N, split):
    out, day = [], []
    with torch.no_grad():
        for st in STEPS:
            if st[1] != split: continue
            for k in (0, 1):
                *x, rows = load(st, k); rest = NE - st[2]; Q = x[3]; at = 0; rows = rows.numpy(); U = np.frombuffer(B, np.int32, st[2], st[6]); lk = {int(e): i for i, e in enumerate(U)} if EXTRA else None
                for a, b in parts(Q):
                    Y = N(*x, a, b).numpy()
                    while at < len(rows) and rows[at, 0] < b:
                        u = rows[at, 0]; j = at
                        while j < len(rows) and rows[j, 0] == u: j += 1
                        y = Y[u - a]; v = np.array([y[o] if o >= 0 else 0. for o in rows[at:j, 1]], np.float32); 
                        q_ = EXTRA.get((st[0], int(U[Q[u, 0]]), int(Q[u, 1])), []) if EXTRA else []; x_ = np.array([y[lk[e]] if e in lk else 0. for e in q_], np.float32)
                        for w in v: out.append(1 / (1 + (y > w).sum() + rest * (0 > w) - (v > w).sum() - (x_ > w).sum() + ((y == w).sum() + rest * (w == 0) - (v == w).sum() - (x_ == w).sum()) / 2)); day.append(st[0])
                        at = j
    return np.array(out), np.array(day)
torch.manual_seed(SEED); np.random.seed(SEED); N = Net(); O = f"net_{DS}_{ARM}_{SEED}"
if len(sys.argv) > 4: N.load_state_dict(torch.load(sys.argv[4]), strict=False); [log("split", z, "MRR %.3f" % (100 * score(N, z)[0].mean())) for z in (2,)]; sys.exit()
opt = torch.optim.Adam(N.parameters(), lr=2e-3); T = [(i, k) for i, st in enumerate(STEPS) if st[1] == 0 for k in (0, 1)]; log(DS, ARM, "train steps", len(T) // 2, "test steps", sum(s[1] == 2 for s in STEPS), "entities stored per step %.0f of %d" % (np.mean([s[2] for s in STEPS]), NE)); best, hist = (-1, 0, None), []
CH = int(os.environ.get("CHUNK", "1"))              # training step = the day's questions, or one of CHUNK random parts of them against the whole list
K, e0 = O + ".ck", 1
if os.path.exists(K):
    k_ = torch.load(K, weights_only=False); N.load_state_dict(k_["N"]); opt.load_state_dict(k_["o"]); best, hist, e0 = k_["best"], k_["hist"], k_["ep"] + 1; torch.set_rng_state(k_["t"]); np.random.set_state(k_["n"]); log("resumed after epoch", e0 - 1)
for ep in range(e0, 13):
    if ep - 1 - best[1] >= 3: break
    L = c = 0
    for x in np.random.permutation(len(T)):
        i, k = T[x]; *z, rows = load(STEPS[i], k); rest = NE - STEPS[i][2]; Q = z[3]
        if CH > 1:                                    # reorder queries at random so that a contiguous slice is a random part; the list is the same set
            pm = torch.from_numpy(np.random.permutation(len(Q))); inv = torch.empty_like(pm); inv[pm] = torch.arange(len(pm)); st = torch.cat([torch.zeros(1, dtype=torch.long), Q[:, 2].cumsum(0)]); ln = Q[pm, 2]
            ix = torch.repeat_interleave(st[pm] - torch.cat([torch.zeros(1, dtype=torch.long), ln.cumsum(0)[:-1]]), ln) + torch.arange(int(ln.sum())); z[3], z[4], z[5] = Q[pm], z[4][ix], z[5][ix]; rows = torch.stack([inv[rows[:, 0]], rows[:, 1]], 1); Q = z[3]
        e = np.linspace(0, len(Q), CH + 1).astype(int)
        for a, b in zip(e[:-1], e[1:]):
            r_ = rows[(rows[:, 0] >= a) & (rows[:, 0] < b)]
            if not len(r_): continue
            y = N(*z, a, b); Z = torch.logaddexp(torch.logsumexp(y, 1), torch.tensor(float(np.log(rest))) if rest else torch.tensor(-1e30)); q = r_[:, 0] - a; o = r_[:, 1]; l = (Z[q] - torch.where(o >= 0, y[q, o.clamp(min=0)], torch.zeros(()))).mean()
            l.backward(); nn.utils.clip_grad_norm_(N.parameters(), 5.); opt.step(); opt.zero_grad(); L += l.item() * len(q); c += len(q)
    m = 100 * score(N, 1)[0].mean(); hist.append(round(float(m), 2)); log(DS, ARM, "ep", ep, "loss %.3f" % (L / c), "valid %.2f" % m)
    if m > best[0]: best = (m, ep, copy.deepcopy(N.state_dict()))
    torch.save(dict(N=N.state_dict(), o=opt.state_dict(), best=best, hist=hist, ep=ep, t=torch.get_rng_state(), n=np.random.get_state()), K + ".t"); os.replace(K + ".t", K)
N.load_state_dict(best[2]); rr, day = score(N, 2); np.savez_compressed(O + ".npz", rr=rr.astype(np.float32), day=day); torch.save(best[2], O + ".pt"); json.dump(dict(set=DS, arm=ARM, seed=SEED, valid=float(best[0]), epoch=best[1], hist=hist, test=float(100 * rr.mean()), n=len(rr)), open(O + ".json", "w")); log("==", DS, ARM, "valid %.2f test %.2f" % (best[0], 100 * rr.mean()))
