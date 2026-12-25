# Smoke 6: Popper cells / rule-plus-exception memory against a small transformer and a count back-off, Law B world.
# World: C cells x P patterns; each cell has a rule outcome; a share of patterns are exceptions, and exceptions are
# frequent (as irregular forms are in language). Log: n Zipf draws of (pattern, outcome). Test: every pattern once.
import json, math, os, sys
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(4)
C, P, K, EXC = 200, 30, 8, 0.10
NS = [1000, 3000, 10000, 30000, 100000]
SEEDS = range(5)


def world(seed):
    r = np.random.default_rng(seed)
    cell = np.repeat(np.arange(C), P)
    rule = r.integers(0, K, C)
    N = C * P
    freq = 1 / np.arange(1, N + 1) ** 1.1
    rank = r.permutation(N)                       # rank[i] = frequency rank of pattern i
    # exceptions are drawn with probability rising with frequency
    w = freq[rank] ** 0.5
    exc = np.zeros(N, bool)
    exc[r.choice(N, int(EXC * N), replace=False, p=w / w.sum())] = True
    y = rule[cell].copy()
    y[exc] = (y[exc] + r.integers(1, K, exc.sum())) % K
    p = freq[rank] / freq.sum()
    return cell, y, exc, p, r


def backoff_predict(pat, cell, y, mode):
    """Memorise seen patterns; for unseen ones use the cell rule estimated by token counts or by distinct patterns
    (Popper cell: a rule hypothesis is supported by distinct agreeing patterns; repeated copies add nothing)."""
    N = C * P
    seen = np.zeros(N, bool)
    seen[pat] = True
    votes = np.zeros((C, K))
    if mode == "token":
        np.add.at(votes, (cell[pat], y[pat]), 1)
    else:
        u = np.flatnonzero(seen)
        np.add.at(votes, (cell[u], y[u]), 1)
    pred = votes.argmax(1)[cell]
    pred[votes.sum(1)[cell] == 0] = -1
    pred[seen] = y[seen]
    return pred, seen


class Tiny(nn.Module):
    def __init__(s, d=64):
        super().__init__()
        s.ep, s.ec, s.pos = nn.Embedding(C * P, d), nn.Embedding(C, d), nn.Parameter(torch.zeros(2, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, dropout=0.0, batch_first=True), 2)
        s.out = nn.Linear(d, K)

    def forward(s, p, c):
        return s.out(s.enc(torch.stack([s.ep(p), s.ec(c)], 1) + s.pos).mean(1))


def transformer_predict(pat, cell, y, seed, wd):
    torch.manual_seed(seed)
    m = Tiny()
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=wd)
    tp, tc, ty = torch.tensor(pat), torch.tensor(cell[pat]), torch.tensor(y[pat])
    steps = int(min(6000, max(1500, 40 * len(pat) / 512)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(0, len(pat), (512,), generator=g)
        loss = nn.functional.cross_entropy(m(tp[i], tc[i]), ty[i])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        allp = torch.arange(C * P)
        return m(allp, torch.tensor(cell)).argmax(1).numpy(), float(loss)


rows = []
for n in NS:
    acc = {}
    for seed in SEEDS:
        cell, y, exc, p, r = world(seed)
        pat = r.choice(C * P, n, p=p)
        preds = {}
        preds["count back-off"], seen = backoff_predict(pat, cell, y, "token")
        preds["popper (distinct)"], _ = backoff_predict(pat, cell, y, "type")
        for wd in (0.0, 0.1):
            preds[f"transformer wd={wd}"], last = transformer_predict(pat, cell, y, seed, wd)
        groups = {"unseen regular": ~seen & ~exc, "seen": seen, "all patterns": np.ones_like(seen)}
        for name, pr in preds.items():
            for gname, gm in groups.items():
                acc.setdefault((name, gname), []).append(float((pr[gm] == y[gm]).mean()))
        acc.setdefault(("-", "share unseen"), []).append(float((~seen).mean()))
    for (name, gname), v in acc.items():
        rows.append(dict(n=n, learner=name, group=gname, mean=float(np.mean(v)), sd=float(np.std(v))))
    print(n, {f"{a}|{b}": round(float(np.mean(v)), 3) for (a, b), v in acc.items() if b in ("unseen regular", "share unseen")}, flush=True)
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke6_popper_result.json"), "w"), indent=1)
