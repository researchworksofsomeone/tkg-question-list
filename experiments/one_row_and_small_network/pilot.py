"""Foresight-training pilot (run log #150). Real ICEWS14, CPU. usage: pilot.py SEED OUT.json"""
import sys, json, time, copy, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("NT", "4")))
SEED, OUT = int(sys.argv[1]), sys.argv[2]
DS = os.environ.get("DS", "ICEWS14s"); D = f"work/nng/work/data/raw/data/{DS}/"
rd = lambda n: np.loadtxt(D + n + ".txt", dtype=np.int64)[:, :4]
tr, va, te = rd("train"), rd("valid"), rd("test")
ut = np.unique(np.concatenate([tr, va, te])[:, 3]); (NE, NR), NT = [int(x) for x in open(D + "stat.txt").read().split()[:2]], len(ut)
def prep(a):
    a = a.copy(); a[:, 3] = np.searchsorted(ut, a[:, 3])
    b = a[:, [2, 1, 0, 3]].copy(); b[:, 1] += NR
    q = np.concatenate([a, b]); return q[np.argsort(q[:, 3], kind="stable")]
tr, va, te = prep(tr), prep(va), prep(te)
Q = np.concatenate([tr, va, te]); n1, n2 = len(tr), len(tr) + len(va)
MAXP = 200
cache = "work/fs/hist14.npz" if DS == "ICEWS14s" else f"work/fs/hist_{DS}.npz"
if os.path.exists(cache):
    z = np.load(cache); ptr, ho, hf, pop = z["ptr"], z["ho"], z["hf"], z["pop"]
else:
    SO, SRO = {}, {}; ptr = [0]; ho, hf = [], []
    cnt = np.zeros((NT, NE), np.float32)
    np.add.at(cnt, (Q[:, 3], Q[:, 2]), 1); cs = np.concatenate([np.zeros((1, NE)), cnt.cumsum(0)])
    pop = np.stack([np.log1p(cs[t] - cs[max(0, t - 7)]) for t in range(NT)]).astype(np.float32)
    i = 0
    while i < len(Q):
        t = Q[i, 3]; j = i
        while j < len(Q) and Q[j, 3] == t: j += 1
        a_o, a_f = [], []
        for s, r, o, _ in Q[i:j]:                       # features use facts strictly before t
            so, sro = SO.get(s, {}), SRO.get((s, r), {})
            it = sorted(so.items(), key=lambda kv: (kv[0] not in sro, -kv[1][0]))[:MAXP]
            for p, (l, c) in it:
                l2, c2 = sro.get(p, (-1, 0))
                a_o.append(p); a_f.append((c2 > 0, np.log1p(t - l2) if c2 else 0, np.log1p(c2), np.log1p(t - l), np.log1p(c)))
            ptr.append(ptr[-1] + len(it))
        ho.append(np.array(a_o, np.int64)); hf.append(np.array(a_f, np.float32).reshape(-1, 5))
        for s, r, o, _ in Q[i:j]:
            d = SO.setdefault(s, {}); d[o] = (t, d.get(o, (0, 0))[1] + 1)
            d = SRO.setdefault((s, r), {}); d[o] = (t, d.get(o, (0, 0))[1] + 1)
        i = j
    ptr, ho, hf = np.array(ptr), np.concatenate(ho), np.concatenate(hf)
    np.savez(cache, ptr=ptr, ho=ho, hf=hf, pop=pop)
ptr_t = ptr; HO, HF, POP = torch.from_numpy(ho), torch.from_numpy(hf), torch.from_numpy(pop)
QT = torch.from_numpy(Q)
truth = {}
for s, r, o, t in Q: truth.setdefault((s, r, t), []).append(o)
def pairs(ix):
    n = ptr[ix + 1] - ptr[ix]; row = np.repeat(np.arange(len(ix)), n)
    pos = np.repeat(ptr[ix] - np.concatenate([[0], n.cumsum()[:-1]]), n) + np.arange(n.sum())
    return torch.from_numpy(row), torch.from_numpy(pos), torch.from_numpy(n.astype(np.float32))
class Emb(nn.Module):
    def __init__(s, d=100, drop=0.0):
        super().__init__(); s.d = d; s.drop = drop
        s.E = nn.Embedding(NE, 2 * d); s.R = nn.Embedding(2 * NR, 2 * d); s.b = nn.Parameter(torch.zeros(NE))
        nn.init.normal_(s.E.weight, std=.05); nn.init.normal_(s.R.weight, std=.05)
    def forward(s, q):
        d = s.d; e, r = s.E(q[:, 0]), s.R(q[:, 1])
        x = torch.cat([e[:, :d] * r[:, :d] - e[:, d:] * r[:, d:], e[:, :d] * r[:, d:] + e[:, d:] * r[:, :d]], 1)
        return F.dropout(x, s.drop, s.training) @ s.E.weight.T + s.b
class Comb(nn.Module):
    """query-dependent weight on the embedding score + history evidence"""
    def __init__(s):
        super().__init__(); s.re = nn.Embedding(2 * NR, 16)
        s.h = nn.Sequential(nn.Linear(5 + 16, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        s.g = nn.Sequential(nn.Linear(16 + 2, 32), nn.ReLU(), nn.Linear(32, 2)); s.use_e = True
    def forward(s, q, ix, emb):
        row, pos, n = pairs(ix); re = s.re(q[:, 1]); f = HF[pos]
        hv = s.h(torch.cat([f, re[row]], 1)).squeeze(1)
        hs = torch.zeros(len(q)).index_add(0, row, f[:, 0])
        g = s.g(torch.cat([re, torch.log1p(n)[:, None], torch.log1p(hs)[:, None]], 1))
        base = F.softplus(g[:, 1:2]) * POP[q[:, 3]]
        if s.use_e: base = base + F.softplus(g[:, :1]) * emb
        return base.index_put((row, HO[pos]), hv, accumulate=True)
def evaluate(score, a, b):
    rr = np.zeros(b - a)
    with torch.no_grad():
        for i in range(a, b, 1024):
            ix = np.arange(i, min(b, i + 1024)); S = score(ix).numpy()
            for k, j in enumerate(ix):
                s, r, o, t = Q[j]; x = S[k]; v = x[o]; f = truth[(s, r, t)]
                gt = (x > v).sum() - (x[f] > v).sum(); eq = (x == v).sum() - (x[f] == v).sum()
                rr[j - a] = 1 / (1 + gt + eq / 2)
    return rr
log = lambda *a: print(f"[{(time.time()-T0)/60:6.1f}m]", *a, flush=True)
T0 = time.time(); RES = {}
def fit(params, score, rows, epochs, lr, wd=0., val=None, shuffle=True, patience=4, train=lambda b: None, snap=None, tag=""):
    opt = torch.optim.Adam(params, lr=lr); best = (-1, 0, None); hist = []
    for ep in range(1, epochs + 1):
        train(True); o_ = rows[np.random.permutation(len(rows))] if shuffle else rows; L = 0
        for i in range(0, len(o_), 1024):
            ix = np.sort(o_[i:i + 1024]) if shuffle else o_[i:i + 1024]
            sc, reg = score(ix); l = F.cross_entropy(sc, QT[ix, 2]); (l + wd * reg).backward(); opt.step(); opt.zero_grad(set_to_none=True); L += l.item() * len(ix)
        train(False)
        if val:
            m = 100 * val().mean(); hist.append(round(m, 2)); 
            if m > best[0]: best = (m, ep, snap())
            log(tag, "ep", ep, "loss %.3f" % (L / len(o_)), "val %.2f" % m)
            if ep - best[1] >= patience: break
    return best, hist
def seed(k): torch.manual_seed(1000 * SEED + k); np.random.seed(1000 * SEED + k)
def save(): json.dump(RES, open(OUT, "w"), indent=1)
def regf(E, q): return ((E.E(q[:, 0]).abs() ** 3).sum() + (E.R(q[:, 1]).abs() ** 3).sum() + (E.E(q[:, 2]).abs() ** 3).sum()) / len(q)
def joint(drop, wd, k, epochs=30, shuffle=True, use_e=True):
    seed(k); E, C = Emb(drop=drop), Comb(); C.use_e = use_e
    tm = lambda b: (E.train(b), C.train(b))
    sc = lambda ix: (C(QT[ix], ix, E(QT[ix]) if use_e else None), regf(E, QT[ix]) if use_e and wd else 0.)
    b, h = fit(list(E.parameters()) + list(C.parameters()) if use_e else list(C.parameters()), sc, np.arange(n1), epochs, 2e-3, wd,
               val=lambda: evaluate(lambda ix: sc(ix)[0], n1, n2), shuffle=shuffle, train=tm,
               snap=lambda: copy.deepcopy((E.state_dict(), C.state_dict())), tag=f"joint d{drop} wd{wd} e{use_e}")
    E.load_state_dict(b[2][0]); C.load_state_dict(b[2][1]); tm(False)
    return b, h, evaluate(lambda ix: sc(ix)[0], n2, len(Q))
def rec(name, b, h, rr):
    RES[name] = dict(valid=b[0], epoch=b[1], hist=h, test=100 * rr.mean()); np.save(OUT + f".{name}.npy", rr); save(); log("==", name, "valid %.2f test %.2f" % (b[0], 100 * rr.mean()))
def emb_only(rows, epochs, drop, wd, k, va_rng=None, patience=3):
    seed(k); E = Emb(drop=drop); sc = lambda ix: (E(QT[ix]), regf(E, QT[ix]) if wd else 0.)
    b, h = fit(E.parameters(), sc, rows, epochs, 2e-3, wd, val=(lambda: evaluate(lambda ix: E(QT[ix]), *va_rng)) if va_rng else None,
               train=E.train, snap=lambda: copy.deepcopy(E.state_dict()), patience=patience, tag="emb")
    if va_rng: E.load_state_dict(b[2])
    E.eval(); return E, b, h
if __name__ == "__main__":
    log("pairs per question", len(ho) / len(Q))
    rec("D_history_only", *joint(0, 0, 1, use_e=False))
    for d, w in ((0., 0.), (.3, 0.), (.5, 0.), (0., 1e-2), (.3, 1e-2), (.5, 1e-1)):
        rec(f"A_joint_d{d}_wd{w}", *joint(d, w, 2))
    rec("B_one_pass", *joint(.3, 0., 3, epochs=1, shuffle=False))
    best = None
    for d, w in ((.3, 0.), (.3, 1e-2), (.5, 1e-1)):
        E, b, h = emb_only(np.arange(n1), 30, d, w, 4, (n1, n2)); rec(f"E_emb_only_d{d}_wd{w}", b, h, evaluate(lambda ix: E(QT[ix]), n2, len(Q)))
        if best is None or b[0] > best[0]: best = (b[0], d, w, b[1], E)
    _, d, w, ne, Efull = best
    tq = Q[:n1, 3]; bd = [int(np.searchsorted(tq, tq[int(n1 * f)])) for f in (.3, .475, .65, .825)] + [n1]
    OOS = np.concatenate([np.arange(bd[k], bd[k + 1]) for k in range(4)])
    folds = [emb_only(np.arange(bd[k]), ne, d, w, 10 + k)[0] for k in range(4)]; log("fold embeddings done")
    which = np.searchsorted(np.array(bd[1:]), np.arange(n1), side="right")
    def oos(ix):
        S = torch.zeros(len(ix), NE); f = which[ix]
        for k in np.unique(f): m = np.flatnonzero(f == k); S[m] = folds[k](QT[ix[m]])
        return S
    for name, src in (("C_foresight", oos), ("A2_stack_in_sample", lambda ix: Efull(QT[ix]))):
        seed(5); C = Comb()
        def sc(ix):
            with torch.no_grad(): e = src(ix) if ix[-1] < n1 else Efull(QT[ix])
            return C(QT[ix], ix, e), 0.
        b, h = fit(C.parameters(), sc, OOS, 30, 2e-3, val=lambda: evaluate(lambda ix: sc(ix)[0], n1, n2), train=C.train,
                   snap=lambda: copy.deepcopy(C.state_dict()), tag=name)
        C.load_state_dict(b[2]); rec(name, b, h, evaluate(lambda ix: sc(ix)[0], n2, len(Q)))
    log("done")
