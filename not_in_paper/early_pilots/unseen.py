# What predicts never-seen pairs? Diagnostic scorers on ICEWS14 test, restricted to unseen-pair queries:
#  pop_rh: objects of relation rh in the last W timestamps; pop_any: objects of anything recently;
#  hop2: entities touched by s's recent partners; mix: pop_rh * (1 + hop2)
import sys, json, numpy as np
exec(open("probe.py").read().split("def mrr")[0])
W = 7
tsort = np.argsort(allf[:, 3], kind="stable"); C = allf[tsort]; tst = np.searchsorted(C[:, 3], np.arange(len(ts) + 1))
def window(t): return C[tst[max(0, t - W)]:tst[t]]
def rank(sc, s, rh, o, t, mask):
    sc = sc.astype(float).copy(); filt = [x for x in truth[(s, rh, t)] if x != o]; sc[filt] = -1; sc[mask] = -1
    return 1 / (1 + (sc > sc[o]).sum() + ((sc == sc[o]).sum() - 1) / 2)
R = {k: [] for k in ("pop_rh", "pop_any", "hop2", "mix", "mix_inv")}
for s, rh, o, t in te:
    h = hist(s, t)
    if len(h) and (h[:, 2] == o).any(): continue
    seen = np.zeros(NE, bool); seen[h[:, 2]] = True; seen[s] = True   # restrict to unseen candidates (fair: the rule part ranks seen ones)
    w = window(t)
    pr = np.bincount(w[w[:, 1] == rh][:, 2], minlength=NE).astype(float)
    pa = np.bincount(w[:, 2], minlength=NE).astype(float)
    hp = np.zeros(NE)
    for x in np.unique(h[-30:, 2]):
        g = hist(x, t)[-30:]; np.add.at(hp, g[:, 2], 1.0)
    # inverse view: who did rh^-1 towards entities like s (objects that act on s's partners)
    R["pop_rh"].append(rank(pr, s, rh, o, t, seen)); R["pop_any"].append(rank(pa, s, rh, o, t, seen))
    R["hop2"].append(rank(hp, s, rh, o, t, seen)); R["mix"].append(rank((pr + 0.1) * (1 + hp), s, rh, o, t, seen))
    R["mix_inv"].append(rank((pr + 0.1) * (1 + hp) * (1 + pa / (pa.max() + 1)), s, rh, o, t, seen))
print({k: round(float(np.mean(v)), 4) for k, v in R.items()}, "n=", len(R["mix"]))
