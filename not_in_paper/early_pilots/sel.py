# Selective prediction (risk-coverage) on real process logs: closure learner's alive-cell confidence vs LSTM max-softmax
# vs back-off n-gram count confidence. Also multi-step suffix prediction (world-model rollout) by Damerau-Levenshtein sim.
import sys, json, numpy as np, torch, torch.nn as nn
from collections import Counter
from seqcl import SeqClosure, END
src = open("run_process.py").read().split("name, path = sys.argv")[0]; exec(src)
def lstm_probs(seqs, vocab, seed, epochs=30):
    torch.manual_seed(seed); np.random.seed(seed)
    idx = {a: i + 1 for i, a in enumerate(vocab)}; idx[END] = len(vocab) + 1; inv = {v: k for k, v in idx.items()}
    X, Y = prefixes(seqs); L = max(len(x) for x in X)
    Xt = torch.zeros(len(X), L, dtype=torch.long); lens = torch.tensor([len(x) for x in X])
    for i, x in enumerate(X): Xt[i, :len(x)] = torch.tensor([idx.get(a, 0) for a in x])
    Yt = torch.tensor([idx[y] for y in Y]); m = LSTMNext(len(vocab) + 1); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            j = perm[i:i + 64]; loss = nn.functional.cross_entropy(m(Xt[j], lens[j]), Yt[j]); opt.zero_grad(); loss.backward(); opt.step()
    def f(xs):
        with torch.no_grad():
            Lx = max(len(x) for x in xs); xt = torch.zeros(len(xs), Lx, dtype=torch.long); ln = torch.tensor([len(x) for x in xs])
            for i, x in enumerate(xs): xt[i, :len(x)] = torch.tensor([idx.get(a, 0) for a in x])
            P = torch.cat([torch.softmax(m(xt[i:i+2048], ln[i:i+2048]), 1) for i in range(0, len(xs), 2048)])
        c, a = P.max(1); return [inv.get(int(o)) for o in a], c.numpy()
    return f
def closure_conf(L, h):
    y, s = L.predict(h); cs = L.cells(h)
    if s == "memory": n = [c for c in cs if c["q"] == "full"][0]["n"]; return y, 3 + n / (n + 1)
    if s == "alive": return y, 2 + max(c["d"] for c in cs if c["alive"] and c["y"] == y) / (1 + max(c["d"] for c in cs if c["alive"] and c["y"] == y))
    if not cs: return y, 0.0
    return y, max(c["purity"] for c in cs)
def backoff_conf(L, h):
    for k in range(L.K, 0, -1):
        c = L.tab[f"last{k}"].get(L.Q[f"last{k}"](h))
        if c: y, m = c.most_common(1)[0]; return y, (m + 1) / (sum(c.values()) + 2)
    return None, 0.0
def rc(correct, conf):
    o = np.argsort(-np.asarray(conf), kind="stable"); c = np.asarray(correct, float)[o]; acc = np.cumsum(c) / np.arange(1, len(c) + 1)
    n = len(c); return dict(aurc=float(np.mean(1 - acc)), **{f"acc@{int(q*100)}": float(acc[int(q * n) - 1]) for q in (0.2, 0.5, 0.8)})
def dl_sim(a, b):
    la, lb = len(a), len(b); d = np.zeros((la + 1, lb + 1)); d[:, 0] = range(la + 1); d[0, :] = range(lb + 1)
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            d[i, j] = min(d[i-1, j] + 1, d[i, j-1] + 1, d[i-1, j-1] + (a[i-1] != b[j-1]))
            if i > 1 and j > 1 and a[i-1] == b[j-2] and a[i-2] == b[j-1]: d[i, j] = min(d[i, j], d[i-2, j-2] + 1)
    return 1 - d[la, lb] / max(la, lb, 1)
name, path = sys.argv[1], sys.argv[2]
seqs = load(path); cut = int(len(seqs) * 2 / 3); train_all, test = seqs[:cut], seqs[cut:]
Xte, Yte = prefixes(test); vocab = sorted({a for s in train_all for a in s}); out = dict(dataset=name, rows=[])
maxlen = max(len(s) for s in train_all) + 5
for frac in [0.05, 0.25, 1.0]:
    tr = train_all[-max(10, int(frac * len(train_all))):]; L = SeqClosure().fit(tr)
    cl = [closure_conf(L, x) for x in Xte]; bo = [backoff_conf(L, x) for x in Xte]
    row = dict(frac=frac, train_cases=len(tr), closure=rc([p == y for (p, _), y in zip(cl, Yte)], [c for _, c in cl]),
               backoff=rc([p == y for (p, _), y in zip(bo, Yte)], [c for _, c in bo]), lstm=[])
    fs = []
    for seed in range(3):
        f = lstm_probs(tr, vocab, seed); p, c = f(Xte); fs.append(f); row["lstm"].append(rc([a == y for a, y in zip(p, Yte)], c))
    # suffix rollout from every prefix (Tax et al. protocol: prefixes of length >= 2), greedy
    pre = [(s[:t], s[t:]) for s in test for t in range(2, len(s))]
    def roll(step, h):
        h = list(h); o = []
        while len(o) < maxlen:
            y = step(h)
            if y in (END, None): break
            o.append(y); h.append(y)
        return o
    row["suffix_closure"] = float(np.mean([dl_sim(roll(lambda h: L.predict(h)[0], p), s) for p, s in pre]))
    row["suffix_backoff"] = float(np.mean([dl_sim(roll(L.backoff, p), s) for p, s in pre]))
    f = fs[0]; row["suffix_lstm_seed0"] = float(np.mean([dl_sim(roll(lambda h: f([h])[0][0], p), s) for p, s in pre[:3000]]))
    row["suffix_n"] = len(pre)
    out["rows"].append(row); print(json.dumps(row), flush=True)
json.dump(out, open(f"result_sel_{name}.json", "w"), indent=1)
