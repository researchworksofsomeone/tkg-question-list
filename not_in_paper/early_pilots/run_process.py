import sys, json, time, csv
import numpy as np, torch, torch.nn as nn
from collections import defaultdict, Counter
from seqcl import SeqClosure, END
torch.set_num_threads(4)

def load(path):
    cases = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            cases[r["CaseID"]].append((r["CompleteTimestamp"], int(r["ActivityID"])))
    order = sorted(cases, key=lambda c: min(t for t, _ in cases[c]))   # chronological by case start (Tax et al.)
    return [[a for _, a in sorted(cases[c])] for c in order]

class LSTMNext(nn.Module):
    def __init__(self, V, d=32, h=100):
        super().__init__(); self.e = nn.Embedding(V + 1, d, padding_idx=0); self.l = nn.LSTM(d, h, 2, batch_first=True); self.o = nn.Linear(h, V + 1)
    def forward(self, x, lens):
        z, _ = self.l(self.e(x)); return self.o(z[torch.arange(len(x)), lens - 1])

def prefixes(seqs):
    X, Y = [], []
    for s in seqs:
        for t in range(1, len(s) + 1):
            X.append(s[:t]); Y.append(s[t] if t < len(s) else END)
    return X, Y

def train_lstm(seqs, vocab, seed, epochs=30):
    torch.manual_seed(seed); np.random.seed(seed)
    idx = {a: i + 1 for i, a in enumerate(vocab)}; idx[END] = len(vocab) + 1
    X, Y = prefixes(seqs)
    L = max(len(x) for x in X)
    Xt = torch.zeros(len(X), L, dtype=torch.long); lens = torch.tensor([len(x) for x in X])
    for i, x in enumerate(X): Xt[i, :len(x)] = torch.tensor([idx.get(a, 0) for a in x])
    Yt = torch.tensor([idx[y] for y in Y])
    m = LSTMNext(len(vocab) + 1); opt = torch.optim.Adam(m.parameters(), 2e-3)
    n = len(X); bs = 64
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            j = perm[i:i + bs]
            loss = nn.functional.cross_entropy(m(Xt[j], lens[j]), Yt[j]); opt.zero_grad(); loss.backward(); opt.step()
    inv = {v: k for k, v in idx.items()}
    def pred(xs):
        with torch.no_grad():
            Lx = max(len(x) for x in xs); xt = torch.zeros(len(xs), Lx, dtype=torch.long); ln = torch.tensor([len(x) for x in xs])
            for i, x in enumerate(xs): xt[i, :len(x)] = torch.tensor([idx.get(a, 0) for a in x])
            out = []
            for i in range(0, len(xs), 2048):
                out += m(xt[i:i + 2048], ln[i:i + 2048]).argmax(1).tolist()
        return [inv.get(o) for o in out]
    return pred

name, path = sys.argv[1], sys.argv[2]
seqs = load(path)
cut = int(len(seqs) * 2 / 3)
train_all, test = seqs[:cut], seqs[cut:]
Xte, Yte = prefixes(test)
vocab = sorted({a for s in train_all for a in s})
res = dict(dataset=name, cases=len(seqs), train_cases=len(train_all), test_prefixes=len(Xte), rows=[])
for frac in [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]:
    tr = train_all[-max(10, int(frac * len(train_all))):]        # the most recent cases before the cut
    L = SeqClosure().fit(tr)
    pc, src = zip(*[L.predict(x) for x in Xte])
    pc = np.array([p == y for p, y in zip(pc, Yte)]); src = np.array(src)
    bo = np.array([L.backoff(x) == y for x, y in zip(Xte, Yte)])
    lstm = []
    for seed in range(3):
        f = train_lstm(tr, vocab, seed)
        lstm.append(float(np.mean([p == y for p, y in zip(f(Xte), Yte)])))
    row = dict(frac=frac, train_cases=len(tr), closure=float(pc.mean()), backoff=float(bo.mean()),
               lstm=float(np.mean(lstm)), lstm_sd=float(np.std(lstm)),
               sources={s: (float((src == s).mean()), float(pc[src == s].mean())) for s in np.unique(src)})
    res["rows"].append(row); print(json.dumps(row), flush=True)
json.dump(res, open(f"result_{name}.json", "w"), indent=1)
