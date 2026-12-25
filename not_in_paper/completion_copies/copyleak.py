"""Second copies of test facts in temporal KG COMPLETION benchmarks (run log #167). Own implementations; CPU.
usage: copyleak.py DATADIR MODEL ARM SEED OUT     MODEL: complex | tcomplex | tntcomplex | desimple
ARM (training set): full | noleak (drop train facts whose fixed mirror is in valid or test) | placebo (drop as many facts of the same relations that are not such mirrors)
Reciprocal relations, full softmax, Adagrad .1, batch 1000, N3 regulariser, as in Lacroix et al. 2020. Epoch chosen on valid; test scored once.
Mirror pairs (r -> r') are found on TRAIN only: at least 95% of the train facts, or of those checked, have (o, r', s) the same day in train+valid+test COUNTS OF TRAIN r."""
import sys, os, time, json, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("NT", "1"))); D, MODEL, ARM, SEED, OUT = sys.argv[1:6]; SEED = int(SEED); RANK = int(os.environ.get("RANK", "156")); EP = int(os.environ.get("EP", "50")); REG, TREG = float(os.environ.get("REG", "1e-2")), float(os.environ.get("TREG", "1e-2"))
rd = lambda n: [tuple(l.rstrip("\n").split("\t")[:4]) for l in open(f"{D}/{n}.txt", encoding="utf-8")]
raw = [rd(n) for n in ("train", "valid", "test")]; al = [x for y in raw for x in y]
ent = {e: i for i, e in enumerate(sorted({x[0] for x in al} | {x[2] for x in al}))}; rel = {r: i for i, r in enumerate(sorted({x[1] for x in al}))}; day = {t: i for i, t in enumerate(sorted({x[3] for x in al}))}
tr, va, te = [np.array([(ent[s], rel[r], ent[o], day[t]) for s, r, o, t in x], np.int64) for x in raw]; NE, NR, NT = len(ent), len(rel), len(day)
allq = np.concatenate([tr, va, te]); P = {}
for s, r, o, t in allq.tolist(): P.setdefault((s, o, t), set()).add(r)
C = np.zeros((NR, NR)); N = np.bincount(allq[:, 1], minlength=NR)
for s, r, o, t in set(map(tuple, allq.tolist())):
    if s != o:
        for q in P.get((o, s, t), ()): C[r, q] += 1
mir = {r: int(C[r].argmax()) for r in range(NR) if N[r] >= 20 and C[r].max() / N[r] >= .95}; names = list(rel)
key = lambda a: set(map(tuple, a.tolist())); held = key(va) | key(te); trs = key(tr)
isleak = np.array([r in mir and (o, mir[r], s, t) in held for s, r, o, t in tr.tolist()]); cand = np.flatnonzero(np.array([r in mir for r in tr[:, 1].tolist()]) & ~isleak)
leakT = np.array([r in mir and (o, mir[r], s, t) in trs for s, r, o, t in te.tolist()]); dupT = np.isin(te[:, 1], list(mir)); T0 = time.time(); log = lambda *a: print(f"[{(time.time()-T0)/60:5.1f}m]", *a, flush=True)
if ARM == "noleak": tr = tr[~isleak]
if ARM == "placebo": tr = np.delete(tr, np.random.default_rng(5).choice(cand, min(isleak.sum(), len(cand)), replace=False), 0)
log(D, MODEL, ARM, "NE", NE, "NR", NR, "NT", NT, "mirror relations", len(mir), "train", len(tr), "dropped", int(isleak.sum()), "test leaked %.3f" % leakT.mean())
inv = lambda a: np.concatenate([a, np.stack([a[:, 2], a[:, 1] + NR, a[:, 0], a[:, 3]], 1)]); truth = {}
for s, r, o, t in inv(allq).tolist(): truth.setdefault((s, r, t), set()).add(o)
torch.manual_seed(SEED); np.random.seed(SEED); k = RANK
class M(nn.Module):
    def __init__(s):
        super().__init__(); e = lambda n, d=2 * k: nn.Embedding(n, d); s.E, s.R = e(NE), e(2 * NR); ps = [s.E, s.R]
        if MODEL in ("tcomplex", "tntcomplex"): s.T = e(NT); ps.append(s.T)
        if MODEL == "tntcomplex": s.R0 = e(2 * NR); ps.append(s.R0)
        for p in ps: p.weight.data *= 1e-2
        if MODEL == "desimple":                                  # diachronic part: 64% of the features, as in DE-SimplE
            s.nd = int(.64 * k); s.H, s.TT = nn.Embedding(NE, k), nn.Embedding(NE, k); s.RH, s.RT = nn.Embedding(2 * NR, k), nn.Embedding(2 * NR, k)
            s.w = nn.ModuleList([nn.Embedding(NE, s.nd) for _ in range(2)]); s.b = nn.ModuleList([nn.Embedding(NE, s.nd) for _ in range(2)])
            for p in (s.H, s.TT, s.RH, s.RT): nn.init.xavier_uniform_(p.weight)
            for p in s.w: nn.init.xavier_uniform_(p.weight); p.weight.data *= 20
            for p in s.b: nn.init.uniform_(p.weight, 0, 6.28)
    def de(s, z, e, t): h = (s.H, s.TT)[z].weight; a = torch.cat([h[:, :s.nd] * torch.sin(s.w[z].weight * (t / NT) + s.b[z].weight), h[:, s.nd:]], 1); return a if e is None else a[e]
    def forward(s, q):
        S, R, O, T = q.T
        if MODEL == "desimple":
            sc = torch.zeros(len(q), NE)
            for t in torch.unique(T):
                m = T == t; a, b = s.de(0, None, float(t)), s.de(1, None, float(t)); sc[m] = .5 * ((a[S[m]] * s.RH(R[m])) @ b.T + (b[S[m]] * s.RT(R[m])) @ a.T)
            return sc, 0.
        c = lambda a: (a[:, :k], a[:, k:]); mul = lambda a, b: (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]); ab = lambda a: torch.sqrt(a[0] ** 2 + a[1] ** 2 + 1e-20) ** 3
        l, r, o = c(s.E(S)), c(s.R(R)), c(s.E(O)); reg = (ab(l).sum() + ab(o).sum()) / len(q); fr = r
        if MODEL != "complex": fr = mul(r, c(s.T(T))); reg = reg + ab(fr).sum() / len(q)
        else: reg = reg + ab(r).sum() / len(q)
        if MODEL == "tntcomplex": r0 = c(s.R0(R)); reg = reg + ab(r0).sum() / len(q); fr = (fr[0] + r0[0], fr[1] + r0[1])
        x = mul(l, fr); y = torch.cat(x, 1) @ s.E.weight.T; rg = REG * reg
        if MODEL != "complex": d = s.T.weight[1:] - s.T.weight[:-1]; rg = rg + TREG * ab(c(d)).sum() / (NT - 1)
        return y, rg
def rrs(score, a):
    q = inv(a); out = np.zeros(len(q))
    with torch.no_grad():
        for i in range(0, len(q), 500):
            Y = score(torch.from_numpy(q[i:i + 500])).numpy()
            for z, (s, r, o, t) in enumerate(q[i:i + 500].tolist()):
                x = Y[z]; f = list(truth[s, r, t]); v = x[o]; out[i + z] = 1 / (1 + (x > v).sum() - (x[f] > v).sum() + ((x == v).sum() - (x[f] == v).sum()) / 2)
    return out
net = M(); opt = torch.optim.Adagrad(net.parameters(), lr=.1) if MODEL != "desimple" else torch.optim.Adam(net.parameters(), lr=1e-3); X = inv(tr); best = (-1, 0, None); hist = []
for ep in range(1, EP + 1):
    p = np.random.permutation(len(X)); L = 0
    if MODEL == "desimple": p = p[np.argsort(X[p, 3] // 4 + np.random.permutation(NT // 4 + 1)[X[p, 3] // 4] * 1000, kind="stable")]     # few days per batch, for speed
    B = [p[i:i + 1000] for i in range(0, len(p), 1000)]
    for b in B: q = torch.from_numpy(X[b]); y, rg = net(q); l = F.cross_entropy(y, q[:, 2]); (l + rg).backward(); opt.step(); opt.zero_grad(set_to_none=True); L += l.item() * len(b)
    if ep % 5 == 0 or ep == 1:
        m = 100 * rrs(lambda q: net(q)[0], va).mean(); hist.append((ep, round(m, 2))); log("ep", ep, "loss %.3f" % (L / len(X)), "valid %.2f" % m)
        if m > best[0]: best = (m, ep, copy.deepcopy(net.state_dict()))
        elif ep - best[1] >= 10: break
net.load_state_dict(best[2]); r = rrs(lambda q: net(q)[0], te); lk = np.tile(leakT, 2); dp = np.tile(dupT, 2)
# the copy rule: put the subjects/objects of the second copy (seen in this arm's training set) on top, then the model's order
S2 = {}; 
for s, r_, o, t in tr.tolist():
    if r_ in mir: S2.setdefault((s, r_, t), set()).add(o); S2.setdefault((o, r_ + NR, t), set()).add(s)
def rule(q):
    Y = net(q)[0].clone()
    for z, (s, r_, _, t) in enumerate(q.tolist()):
        b = r_ % NR
        if b in mir:
            h = S2.get((s, mir[b] + (NR if r_ < NR else 0), t))        # (s, r, ?) has its copy as (?, mirror, s)
            if h: Y[z, list(h)] += 1e4
    return Y
r2 = rrs(rule, te); res = dict(data=D, model=MODEL, arm=ARM, seed=SEED, rank=RANK, valid=best[0], epoch=best[1], hist=hist, leaked_share=float(leakT.mean()), mirrors={names[a]: names[b] for a, b in mir.items()}, test=100 * r.mean(), test_leaked=100 * r[lk].mean(), test_clean=100 * r[~lk].mean(), test_with_copy_rule=100 * r2.mean(), rule_leaked=100 * r2[lk].mean())
np.save(OUT + ".rr.npy", np.stack([r, r2])); json.dump(res, open(OUT, "w"), indent=1); log({k_: v for k_, v in res.items() if k_.startswith(("test", "rule", "valid"))})
