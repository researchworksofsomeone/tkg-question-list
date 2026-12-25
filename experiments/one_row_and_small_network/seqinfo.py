"""Information test (run log #151): raw event sequences vs counts, entity-id-free. usage: seqinfo.py SEED OUT.json"""
import sys; sys.path.insert(0, "experiments/one_row_and_small_network")
from pilot import *
K, dm = 8, 48
def index(key):                                            # events sorted by (key, t)
    o = np.lexsort((Q[:, 3], key)); return o, key[o] * NT + Q[o, 3], key[o]
pk = Q[:, 0] * NE + Q[:, 2]
Po, Pk, Pg = index(pk); Oo, Ok, Og = index(Q[:, 0])        # Q holds both directions, so subject-keyed = all events of an entity
own = np.repeat(np.arange(len(Q)), np.diff(ptr))           # question of each candidate row
def last(ko, order, keys, grp, t):
    end = np.searchsorted(keys, ko * NT + t); st = np.searchsorted(grp, ko); st = np.maximum(st, end - K)
    j = end[:, None] - 1 - np.arange(K)[None]; ok = j >= st[:, None]; e = order[np.where(ok, j, 0)]
    return torch.from_numpy(Q[e, 1]), torch.from_numpy(np.log1p(np.maximum(t[:, None] - Q[e, 3], 0)).astype(np.float32)), torch.from_numpy(ok)
class Pool(nn.Module):
    def __init__(s):
        super().__init__(); s.r = nn.Embedding(2 * NR, dm); s.a = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, dm))
        s.k = nn.Linear(dm, dm); s.q = nn.Embedding(2 * NR, dm); s.v = nn.Linear(dm, dm)
    def forward(s, qr, rel, age, ok):
        x = torch.relu(s.k(s.r(rel) + s.a(age[..., None]))); w = (x * s.q(qr)[:, None]).sum(-1) / dm ** .5
        soft = torch.softmax(w.masked_fill(~ok, -30), 1) * ok; add = torch.sigmoid(w) * ok
        v = s.v(x); return torch.cat([(soft[..., None] * v).sum(1), torch.log1p(add.sum(1))[:, None], (add[..., None] * v).sum(1) / K], 1)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.p, s.o = Pool(), Pool(); s.re = nn.Embedding(2 * NR, 16); m = 2 * (2 * dm + 1) + 5 + 16
        s.f = nn.Sequential(nn.Linear(m, 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)); s.g = nn.Linear(16, 1)
    def forward(s, q, ix):
        row, pos, _ = pairs(ix); c = HO[pos].numpy(); rn = row.numpy(); qs, t = Q[ix[rn], 0], Q[ix[rn], 3]; qr = q[row, 1]
        P = s.p(qr, *last(qs * NE + c, Po, Pk, Pg, t)); O = s.o(qr, *last(c, Oo, Ok, Og, t)); re = s.re(q[:, 1])
        h = s.f(torch.cat([P, O, HF[pos], re[row]], 1)).squeeze(1)
        return (F.softplus(s.g(re)) * POP[q[:, 3]]).index_put((row, HO[pos]), h, accumulate=True)
seed(7); N = Net(); sc = lambda ix: (N(QT[ix], ix), 0.)
b, h = fit(N.parameters(), sc, np.arange(n1), 20, 2e-3, val=lambda: evaluate(lambda ix: sc(ix)[0], n1, n2), train=N.train, patience=3,
           snap=lambda: copy.deepcopy(N.state_dict()), tag="seq")
N.load_state_dict(b[2]); N.eval(); np.save(OUT + ".valid_rr.npy", evaluate(lambda ix: sc(ix)[0], n1, n2)); torch.save(b[2], OUT + ".pt")
RES["seq"] = dict(valid=b[0], epoch=b[1], hist=h); save(); log("== seq valid %.2f (rule: 48.8)" % b[0])
