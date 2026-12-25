"""Text prior for ICEWS14: frozen MiniLM embeddings of entity/relation names -> small MLP + diagonal relation
bilinear, trained ONLY on train.txt facts (both directions, softmax over all entities). Saves the projected entity
matrix and relation vectors so score(s, r, :) = (H[s] * G[r]) @ H.T. Usage: python3 text_prior.py EMB.npz DATADIR OUT.npz"""
import sys, numpy as np, torch
torch.manual_seed(0); np.random.seed(0)
emb = np.load(sys.argv[1]); D = sys.argv[2]
E = torch.tensor(emb["ent"]); Rt = torch.tensor(emb["rel"]); NE, NR = len(E), len(Rt)
tr = np.loadtxt(f"{D}/train.txt", dtype=np.int64, usecols=(0, 1, 2))
X = np.concatenate([tr, np.stack([tr[:, 2], tr[:, 1] + NR, tr[:, 0]], 1)])
va = np.loadtxt(f"{D}/valid.txt", dtype=np.int64, usecols=(0, 1, 2))
V = np.concatenate([va, np.stack([va[:, 2], va[:, 1] + NR, va[:, 0]], 1)])
d = 256
proj = torch.nn.Sequential(torch.nn.Linear(384, d), torch.nn.GELU(), torch.nn.Linear(d, d))
rproj = torch.nn.Linear(384, d); inv = torch.nn.Parameter(torch.zeros(d))
opt = torch.optim.Adam(list(proj.parameters()) + list(rproj.parameters()) + [inv], lr=1e-3)
def G():
    g = rproj(Rt); return torch.cat([g, g + inv])
def loss_on(B):
    H = proj(E); g = G()
    s = (H[B[:, 0]] * g[B[:, 1]]) @ H.T
    return torch.nn.functional.cross_entropy(s, B[:, 2])
Xt, Vt = torch.tensor(X), torch.tensor(V)
best, keep = 1e9, None
for ep in range(15):
    perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 2048):
        opt.zero_grad(); l = loss_on(Xt[perm[i:i + 2048]]); l.backward(); opt.step()
    with torch.no_grad():
        vl = float(np.mean([loss_on(Vt[i:i + 4096]).item() for i in range(0, len(Vt), 4096)]))
    print(f"epoch {ep + 1}: valid CE {vl:.3f}", flush=True)
    if vl < best:
        best = vl
        with torch.no_grad():
            keep = dict(H=proj(E).numpy(), G=G().numpy())
np.savez(sys.argv[3], **keep)
print("saved, best valid CE", round(best, 3))
