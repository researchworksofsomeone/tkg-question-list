import sys, json, time
import numpy as np, torch, torch.nn as nn
from collections import Counter
from seqcl import SeqClosure
torch.set_num_threads(4)
D = "work/data_seq/"
def load(f):
    return Counter(tuple(int(x) for x in l.split()) for l in open(D + f) if l.strip())
train = [list(s) for s, c in load("hdfs_train").items() for _ in range(c)]
tn, ta = load("hdfs_test_normal"), load("hdfs_test_abnormal")
H, G = 10, 9
V = 30

class LSTMw(nn.Module):
    def __init__(s): super().__init__(); s.e = nn.Embedding(V + 1, 32); s.l = nn.LSTM(32, 64, 2, batch_first=True); s.o = nn.Linear(64, V + 1)
    def forward(s, x): z, _ = s.l(s.e(x)); return s.o(z[:, -1])

def windows(seqs):
    X, Y = [], []
    for s in seqs:
        for t in range(1, len(s)):
            h = s[max(0, t - H):t]; X.append([0] * (H - len(h)) + h); Y.append(s[t])
    return torch.tensor(X), torch.tensor(Y)

def deeplog(seqs, seed, epochs=60):
    torch.manual_seed(seed); m = LSTMw(); opt = torch.optim.Adam(m.parameters(), 2e-3)
    X, Y = windows(seqs)
    for ep in range(epochs):
        p = torch.randperm(len(X))
        for i in range(0, len(X), 256):
            j = p[i:i + 256]; l = nn.functional.cross_entropy(m(X[j]), Y[j]); opt.zero_grad(); l.backward(); opt.step()
    def flag(s):
        X, Y = windows([list(s)])
        if len(X) == 0: return False
        with torch.no_grad(): top = m(X).topk(G, 1).indices
        return bool((~(top == Y[:, None]).any(1)).any())
    return flag

def closure_flag(L):
    def flag(s):
        s = list(s)
        return any(s[t] not in L.allowed(s[max(0, t - H):t], H) for t in range(1, len(s)))
    return flag

def prf(flag):
    fp = sum(c for s, c in tn.items() if flag(s)); tp = sum(c for s, c in ta.items() if flag(s))
    fn = sum(ta.values()) - tp
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return dict(P=P, R=R, F1=2 * P * R / max(P + R, 1e-9), FP=fp, FN=fn)

out = dict(train_sessions=len(train), test_normal=sum(tn.values()), test_abnormal=sum(ta.values()),
           unique_normal=len(tn), unique_abnormal=len(ta), rows=[])
rng = np.random.default_rng(0)
for frac in [0.01, 0.05, 0.2, 1.0]:
    tr = [train[i] for i in sorted(rng.choice(len(train), max(5, int(frac * len(train))), replace=False))]
    t0 = time.time(); L = SeqClosure(K=H).fit(tr); c = prf(closure_flag(L)); tc = time.time() - t0
    dl = []
    for seed in range(3):
        t0 = time.time(); dl.append(prf(deeplog(tr, seed))); td = time.time() - t0
    row = dict(frac=frac, train_sessions=len(tr), closure=c, closure_seconds=tc,
               deeplog_F1=float(np.mean([d["F1"] for d in dl])), deeplog_F1_sd=float(np.std([d["F1"] for d in dl])),
               deeplog_P=float(np.mean([d["P"] for d in dl])), deeplog_R=float(np.mean([d["R"] for d in dl])), deeplog_seconds=td)
    out["rows"].append(row); print(json.dumps(row), flush=True)
json.dump(out, open("result_hdfs.json", "w"), indent=1)
