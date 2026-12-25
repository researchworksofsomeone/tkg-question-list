# Orbit closure for unseen pairs: s' in the behavioural orbit of s (shared (r,o) history before t, Jaccard) donates
# its (rh, o) facts. Combined lexicographically under the length-1 rule score.
import sys, json, numpy as np, time
exec(open("probe.py").read().split("def mrr")[0])
K = int(sys.argv[3]) if len(sys.argv) > 3 else 20
# per-(r,o) index of subjects over time: rows of A sorted by subject; build inverted index object->rows
ordo = np.lexsort((allf[:, 3], allf[:, 2])); B = allf[ordo]; ostarts = np.searchsorted(B[:, 2], np.arange(NE + 1))
def ohist(o, t):
    g = B[ostarts[o]:ostarts[o + 1]]; return g[g[:, 3] < t]
def orbit_scores(s, rh, t):
    h = hist(s, t)
    if len(h) == 0: return np.zeros(NE)
    mine = set(h[:, 2].tolist()); sim = np.zeros(NE)
    for x in mine:                     # subjects that touched the same objects
        g = ohist(x, t); np.add.at(sim, g[:, 0], 1.0)
    sim[s] = 0
    deg = np.diff(starts); top = np.argsort(-sim / np.sqrt(deg + 1))[:K]
    out = np.zeros(NE)
    for s2 in top:
        if sim[s2] <= 0: continue
        g = hist(s2, t); g = g[g[:, 1] == rh]
        np.add.at(out, g[:, 2], sim[s2] / np.sqrt(deg[s2] + 1) * np.exp(-LAM * (t - g[:, 3])))
    return out / (out.max() + 1e-12)
for ALPHA in (0.05, 0.3):
    rr, seen = [], []; t0 = time.time()
    for s, rh, o, t in te:
        h = hist(s, t); sc1 = scores(s, rh, t, False); sc1 = sc1 if sc1 is not None else np.zeros(NE)
        sc = sc1 + ALPHA * orbit_scores(s, rh, t)
        filt = [x for x in truth[(s, rh, t)] if x != o]; sc[filt] = -1
        rr.append(1 / (1 + (sc > sc[o]).sum() + ((sc == sc[o]).sum() - 1) / 2)); seen.append(len(h) > 0 and (h[:, 2] == o).any())
    rr, seen = np.array(rr), np.array(seen)
    print(json.dumps(dict(alpha=ALPHA, K=K, MRR=float(rr.mean()), H1=float((rr >= 1).mean()), H10=float((rr >= 1 / 10.5).mean()), MRR_unseen_pair=float(rr[~seen].mean()), sec=round(time.time() - t0))), flush=True)
