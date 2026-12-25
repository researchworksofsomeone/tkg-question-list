"""joint.py on any dataset, trained on the last ROWS training questions, chosen on valid, scored once on test (labs #165, #166).
usage: jointds.py ARM SEED OUT  (ARM strict = indep without any list input)   env DS, ROWS, NT, EP"""
import sys, os
F_ = "experiments/one_row_and_small_network/"; sys.path.insert(0, F_); ARM_, SEED_, OUT_ = sys.argv[1:4]
src = open(F_ + "joint.py").read(); src = src[:src.index('if __name__ == "__main__":')]
def sub(a, b):
    global src; assert src.count(a) == 1, a; src = src.replace(a, b)
sub('np.load("work/fs/qset14.npz")', 'np.load(f"work/fs/qp_{DS}.npz")'); sub("while i < n2:", "n3 = len(Q)\nwhile i < n3:"); sub("while j < n2 and", "while j < n3 and"); sub("np.zeros((n2, 5)", "np.zeros((n3, 5)")
sub("def valid(N):\n    rr = np.zeros(n2 - n1)", "def score(N, a, z_):\n    rr = np.zeros(z_ - a)"); sub("if i < n1: continue", "if i < a or i >= z_: continue"); sub("rr[k - n1]", "rr[k - a]")
sub("I, J = torch.where(S[:, None] != S[None])", "I, J = torch.where(S[:, None] != S[None]) if ARM != 'strict' else (torch.zeros(0, dtype=torch.long),) * 2")
sub('if ARM.startswith("indep"): return b', 'if ARM.startswith("indep") or ARM == "strict": return b')
import re; pl = open(F_ + "pilot.py").read(); pl = pl[:pl.index('if __name__ == "__main__":')]; a_ = 'cache = "work/fs/hist14.npz" if DS == "ICEWS14s" else f"work/fs/hist_{DS}.npz"'; assert pl.count(a_) == 1 and pl.count('z["hf"], z["pop"]') == 1
pl = pl.replace(a_, 'cache = f"work/fs/hp_{DS}.npz"').replace('z["ho"], z["hf"]', 'z["ho"].astype(np.int64), z["hf"].astype(np.float32)')
sub("from pilot import *", ""); src = pl + "\n" + src
# CHUNK > 1: a training step scores a random part of the day's rows, always against the whole day's list (indep and strict only)
sub("def forward(s, u):\n        q = QT[u]; m = len(q); S, R = q[:, 0], q[:, 1]", "def forward(s, u, c=None):\n        q = QT[u]; S, R = q[:, 0], q[:, 1]; SJ, RJ = S, R\n        if c is not None: assert ARM in ('indep', 'strict'); u = u[c]; q = QT[u]; S, R = q[:, 0], q[:, 1]\n        m = len(q)")
sub("I, J = torch.where(S[:, None] != S[None]) if", "I, J = torch.where(S[:, None] != SJ[None]) if")
sub("(I, S[J]), (R[I] == R[J]).float()", "(I, SJ[J]), (R[I] == RJ[J]).float()"); sub("(I, S[J]), (s.qa[R[I]] * s.qb[R[J]]).sum(1) + s.qc[R[J], 0]", "(I, SJ[J]), (s.qa[R[I]] * s.qb[RJ[J]]).sum(1) + s.qc[RJ[J], 0]")
sys.argv = ["joint", SEED_, OUT_] ; ARM_line = 'ARM = sys.argv[1]; sys.argv = [sys.argv[0]] + sys.argv[2:]'; sub(ARM_line, "ARM = ARM_\nif ARM == 'strict': pass")
exec(compile(src, "joint_src", "exec"))
if ARM == "strict": A.zero_(); G.zero_()
truth = {k: sorted(set(v)) for k, v in truth.items()}      # repeated rows (WIKI, YAGO) would be subtracted twice from the filtered rank
CHUNK = int(os.environ.get("CHUNK", "1")); ROWS, EP = int(os.environ["ROWS"]), int(os.environ.get("EP", "12"))
seed(40); N = Net(); opt = torch.optim.Adam(N.parameters(), lr=2e-3); T = [g for g in groups if n1 - ROWS <= g[0] < n1]; assert all(g[1] <= n1 for g in T)
log(DS, ARM, "train days", len(T) // 2, "questions", sum(g[1] - g[0] for g in T)); best = (-1, 0, None); hist = []
for ep in range(1, EP + 1):
    L = 0; c = 0
    for x in np.random.permutation(len(T)):
        i, j, u, bk = T[x]
        for w in ([None] if CHUNK == 1 else np.array_split(np.random.permutation(len(u)), CHUNK)):
            if w is None: y = N(u); l = F.cross_entropy(y[torch.from_numpy(bk)], QT[i:j, 2]); n_ = j - i
            else:
                at = np.full(len(u), -1); at[w] = np.arange(len(w)); k = np.flatnonzero(at[bk] >= 0); n_ = len(k); y = N(u, w); l = F.cross_entropy(y[torch.from_numpy(at[bk[k]])], QT[i:j, 2][torch.from_numpy(k)])
            l.backward(); nn.utils.clip_grad_norm_(N.parameters(), 5.); opt.step(); opt.zero_grad(); L += l.item() * n_; c += n_
    rr = score(N, n1, n2); m = 100 * rr.mean(); hist.append(round(m, 2)); log(ARM, "ep", ep, "loss %.3f" % (L / c), "val %.2f" % m)
    if m > best[0]: best = (m, ep, copy.deepcopy(N.state_dict())); np.save(OUT + ".rr.npy", rr); torch.save(best[2], OUT + ".pt")
    if ep - best[1] >= 3: break
N.load_state_dict(best[2]); t = score(N, n2, len(Q)); np.save(OUT + ".test_rr.npy", t)
RES[ARM] = dict(valid=best[0], epoch=best[1], hist=hist, test=100 * t.mean()); save(); log("==", DS, ARM, "valid %.2f test %.2f" % (best[0], 100 * t.mean()))
