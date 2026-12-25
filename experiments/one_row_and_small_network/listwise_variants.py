"""Cheap information tests for three suggested architectures (run log #152). Real ICEWS14, valid only.
Extra evidence per candidate, all strictly before t: decayed pair weight W_h(s,o), decayed two-hop (W_h W_h)(s,o), decayed degrees.
 exchange : pair-specific interaction after activity and popularity are cancelled, log W_h(s,o) - log d_h(s) - log d_h(o) (+ switching across h)
 episode  : co-membership in a currently active episode, proxied by decayed weighted paths s-x-o at short half-lives
usage: listwise_variants.py ARM SEED OUT"""
import sys; sys.path.insert(0, "experiments/one_row_and_small_network")
ARM = sys.argv[1]; sys.argv = [sys.argv[0]] + sys.argv[2:]
import pilot as P
from pilot import *
HL = (2., 10., 60.); c2 = "work/fs/hist14x.npz"
if not os.path.exists(c2):
    W = [np.zeros((NE, NE), np.float32) for _ in HL]; ptr2, H2, X2 = [0], [], []; i = 0
    while i < n2:                                         # train and valid questions only; test is never touched
        t = Q[i, 3]; j = i
        while j < n2 and Q[j, 3] == t: j += 1
        us, inv = np.unique(Q[i:j, 0], return_inverse=True)
        R1 = [w[us] for w in W]; dg = [w.sum(1) for w in W]
        nz = [np.flatnonzero(d > 1e-4) for d in dg]
        R2 = [np.asarray(torch.from_numpy(r[:, z]) @ torch.from_numpy(w[z])) for r, w, z in zip(R1, W, nz)]
        for k in range(len(us)):
            pass
        extra = np.argpartition(-R2[1], 50, 1)[:, :50]
        for a in range(i, j):
            u = inv[a - i]; old = ho[ptr[a]:ptr[a + 1]]; new = np.setdiff1d(extra[u][R2[1][u, extra[u]] > 0], old)
            c = np.concatenate([old, new]); f = np.zeros((len(c), 5 + 12), np.float32); f[:len(old), :5] = hf[ptr[a]:ptr[a + 1]]
            for h in range(3):
                f[:, 5 + h] = R1[h][u, c]; f[:, 8 + h] = R2[h][u, c]; f[:, 11 + h] = dg[h][c]; f[:, 14 + h] = dg[h][us[u]]
            f[:, 5:] = np.log(f[:, 5:] + 1e-3); H2.append(c); X2.append(f.astype(np.float16)); ptr2.append(ptr2[-1] + len(c))
        for w, h in zip(W, HL):
            w *= .5 ** (1 / h); np.add.at(w, (Q[i:j, 0], Q[i:j, 2]), 1)
        i = j
    np.savez(c2, ptr=np.array(ptr2), ho=np.concatenate(H2), x=np.concatenate(X2)); del W
z = np.load(c2); p2, ho2, x2 = z["ptr"], z["ho"], torch.from_numpy(z["x"]); P.ptr = p2; P.HO = torch.from_numpy(ho2)
use = {"base": [], "exchange": ["ex"], "episode": ["ep"], "both": ["ex", "ep"]}[ARM]
nf = 5 + 6 * ("ex" in use) + 3 * ("ep" in use)
class FX:
    def __getitem__(s, pos):
        x = x2[pos].float(); o = [x[:, :5]]
        if "ex" in use: g = x[:, 5:8] - x[:, 11:14] - x[:, 14:17]; o += [g, g[:, :1] - g[:, 1:2], g[:, 1:2] - g[:, 2:3], g[:, :1] - g[:, 2:3]]
        if "ep" in use: o += [x[:, 8:11]]
        return torch.cat(o, 1)
P.HF = FX()
seed(20); C = Comb(); C.h[0] = nn.Linear(nf + 16, 64); C.use_e = False
sc = lambda ix: (C(QT[ix], ix, None), 0.)
rec_ = np.mean([Q[a, 2] in set(ho2[p2[a]:p2[a + 1]]) for a in range(n1, n2, 7)]); log(ARM, "features ready, valid recall %.3f" % rec_)
b, h = fit(C.parameters(), sc, np.arange(n1), 25, 2e-3, val=lambda: evaluate(lambda ix: sc(ix)[0], n1, n2), train=C.train, snap=lambda: copy.deepcopy(C.state_dict()), tag=ARM)
C.load_state_dict(b[2]); np.save(OUT + ".valid_rr.npy", evaluate(lambda ix: sc(ix)[0], n1, n2))
RES[ARM] = dict(valid=b[0], epoch=b[1], hist=h); save(); log("==", ARM, "valid %.2f" % b[0])
