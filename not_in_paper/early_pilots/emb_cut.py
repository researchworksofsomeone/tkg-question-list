# Static ComplEx (1-N, reciprocal relations) on training facts only; saves entity/relation embeddings for the ranker.
import sys, numpy as np, torch, time
D, out, dim, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(2); torch.manual_seed(0)
exec(open("probe.py").read().split("rng = np.random")[0].replace("D = sys.argv[1]; LAM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1", "LAM=0.03"))
T0 = int(np.quantile(tr[:, 3], 0.75)); X = torch.tensor(tr[tr[:, 3] < T0][:, :3]); print('T0', T0, len(X))
Er = torch.nn.Embedding(NE, dim); Ei = torch.nn.Embedding(NE, dim); Rr = torch.nn.Embedding(NR2, dim); Ri = torch.nn.Embedding(NR2, dim)
for e in (Er, Ei, Rr, Ri): torch.nn.init.normal_(e.weight, std=1e-3)
ps = [p for e in (Er, Ei, Rr, Ri) for p in e.parameters()]; opt = torch.optim.Adagrad(ps, lr=0.1)
def score(s, r):
    a, b, c, d = Er(s), Ei(s), Rr(r), Ri(r)
    return (a * c - b * d) @ Er.weight.T + (a * d + b * c) @ Ei.weight.T
t0 = time.time()
for ep in range(epochs):
    perm = torch.randperm(len(X)); tot = 0
    for i in range(0, len(X), 1000):
        b = X[perm[i:i + 1000]]; sc = score(b[:, 0], b[:, 1])
        loss = torch.nn.functional.cross_entropy(sc, b[:, 2]) + 5e-3 * sum((e(b[:, j]) ** 2).sum() / len(b) for e, j in ((Er, 0), (Ei, 0), (Rr, 1), (Ri, 1)))
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    print(ep, round(tot, 1), round(time.time() - t0), flush=True)
np.savez(out, Er=Er.weight.detach().numpy(), Ei=Ei.weight.detach().numpy(), Rr=Rr.weight.detach().numpy(), Ri=Ri.weight.detach().numpy())
