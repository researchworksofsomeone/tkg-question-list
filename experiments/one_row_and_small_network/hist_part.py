"""History features (same definition as pilot.py) and list features for the last ROWS training questions, valid and test. env DS, ROWS"""
import os, sys, numpy as np
DS, ROWS = os.environ["DS"], int(os.environ["ROWS"]); D = f"work/nng/work/data/raw/data/{DS}/"; MAXP = 200
rd = lambda n: np.loadtxt(D + n + ".txt", dtype=np.int64)[:, :4]
sp = [rd(n) for n in ("train", "valid", "test")]; ut = np.unique(np.concatenate(sp)[:, 3]); (NE, NR), NT = [int(x) for x in open(D + "stat.txt").read().split()[:2]], len(ut)
def prep(a):
    a = a.copy(); a[:, 3] = np.searchsorted(ut, a[:, 3]); b = a[:, [2, 1, 0, 3]].copy(); b[:, 1] += NR; q = np.concatenate([a, b]); return q[np.argsort(q[:, 3], kind="stable")]
sp = [prep(x) for x in sp]; Q = np.concatenate(sp); n1 = len(sp[0]); start = max(0, n1 - ROWS)
cnt = np.zeros((NT, NE), np.float32); np.add.at(cnt, (Q[:, 3], Q[:, 2]), 1); cs = np.concatenate([np.zeros((1, NE)), cnt.cumsum(0)]); pop = np.stack([np.log1p(cs[t] - cs[max(0, t - 7)]) for t in range(NT)]).astype(np.float32)
A, G = np.zeros((NT, 2, NE), np.float32), np.zeros((NT, 2, NE), np.float32); SO, SRO = {}, {}; ln = np.zeros(len(Q), np.int64); ho, hf = [], []; i = 0
while i < len(Q):
    t = int(Q[i, 3]); j = i
    while j < len(Q) and Q[j, 3] == t: j += 1
    day = Q[i:j].tolist(); mem = {}
    if j > start:
        for k, (s, r, o, _) in enumerate(day):
            if (s, r) not in mem:
                so, sro = SO.get(s, {}), SRO.get((s, r), {}); d = int(r >= NR); A[t, d, s] += 1
                if sro: G[t, d, list(sro)] += 1
                it = sorted(so.items(), key=lambda kv: (kv[0] not in sro, -kv[1][0]))[:MAXP]; p = np.array([x[0] for x in it], np.int64); f = np.zeros((len(it), 5), np.float32)
                for z, (e, (l, c)) in enumerate(it):
                    l2, c2 = sro.get(e, (-1, 0)); f[z] = c2 > 0, t - l2 if c2 else 0, c2, t - l, c
                f[:, 1:] = np.log1p(f[:, 1:]); mem[s, r] = p, f
            if i + k >= start: p, f = mem[s, r]; ho.append(p); hf.append(f); ln[i + k] = len(p)
    for s, r, o, _ in day:
        d = SO.setdefault(s, {}); d[o] = (t, d.get(o, (0, 0))[1] + 1); d = SRO.setdefault((s, r), {}); d[o] = (t, d.get(o, (0, 0))[1] + 1)
    i = j
ptr = np.concatenate([[0], ln.cumsum()]); h, q = f"work/fs/hp_{DS}.npz", f"work/fs/qp_{DS}.npz"
np.savez(h, ptr=ptr, ho=np.concatenate(ho).astype(np.int32), hf=np.concatenate(hf).astype(np.float16), pop=pop); np.savez(q, A=A, G=G); print(DS, "questions", len(Q) - start, "pairs", int(ptr[-1]))
if DS == "ICEWS14s":
    z = np.load("work/fs/hist14.npz"); a = z["ptr"][start]; y = np.load("work/fs/qsetT_ICEWS14s.npz"); d0 = Q[start, 3] + 1
    print("same as pilot: ids", (z["ho"][a:] == np.concatenate(ho)).all(), "feature diff", abs(z["hf"][a:] - np.concatenate(hf)).max(), "list", (y["A"][d0:] == A[d0:]).all(), (y["G"][d0:] == G[d0:]).all())
