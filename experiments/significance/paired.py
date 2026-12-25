"""Paired significance of ours vs reproduced baselines on per-question test reciprocal rank (single seeds, joined on
(s, r, o, t)). Paired bootstrap (10k resamples of questions) for the MRR difference, and a two-sided paired sign-flip
permutation test. Inputs: blend_{name}.pkl (keys, ours, freqdiff) and CognTKE ICEWS14 seed-2 dump."""
import pickle, sys, json, numpy as np
D = sys.argv[1]; rng = np.random.default_rng(0); out = {}
def test(a, b, B=10000):
    d = a - b; n = len(d); m = d.mean()
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    flips = np.array([(d * rng.choice([-1, 1], n)).mean() for _ in range(B)])
    p = (1 + (np.abs(flips) >= abs(m)).sum()) / (B + 1)
    return dict(n=n, diff=100 * m, ci=[100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)], p=p,
                win=float((d > 0).mean()), loss=float((d < 0).mean()))
for name in ["ICEWS14", "ICEWS18", "ICEWS05-15"]:
    Bl = pickle.load(open(f"{D}/blend_{name}.pkl", "rb"))
    o, f = np.asarray(Bl["ours"], float), np.asarray(Bl["freqdiff"], float)
    out[f"{name} ours-FreqDiff"] = r = test(o, f); print(name, "vs FreqDiff", r, flush=True)
    if name == "ICEWS14":
        Z = np.load(f"{D}/cogntke_ICEWS14_seed2_best.npz"); q = Z["test_query"].copy(); q[:, 3] -= 1
        idx = {tuple(k): i for i, k in enumerate(map(tuple, np.asarray(Bl["keys"]).tolist()))}
        j = np.array([idx[tuple(k)] for k in q.tolist()])
        c = 1.0 / Z["test_rank_ties_half"]
        out[f"{name} ours-CognTKE"] = r = test(o[j], c); print(name, "vs CognTKE", r, flush=True)
json.dump(out, open("experiments/significance/paired.json", "w"), indent=1)
