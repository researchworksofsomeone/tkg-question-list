"""Day-block paired bootstrap (fact- and day-clustered: both queries of a fact share a day) and seed-level tests."""
import pickle, glob, numpy as np
from scipy import stats
rng = np.random.default_rng(0); NB = 10000
def day_sums(rr, days):
    u, inv = np.unique(days, return_inverse=True); return np.bincount(inv, weights=rr), np.bincount(inv)
def boot(da, db, n):
    D = len(n); diff = (da.sum() - db.sum()) / n.sum(); idx = rng.integers(0, D, (NB, D))
    bd = (da[idx].sum(1) - db[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(bd, [2.5, 97.5]); p = 2 * min((bd <= 0).mean(), (bd >= 0).mean()); return 100 * diff, 100 * lo, 100 * hi, max(p, 1 / NB)
def bok(path):                      # baseline per-day sums from best-of-K arrays (sample 0 = standard evaluation)
    z = np.load(path); rr = 1.0 / z["FR"][0].astype(float); days = np.repeat(np.arange(len(z["n"])), z["n"]); return day_sums(rr, days)
out = []
def row(ds, a, b, da, db, n, note=""):
    d, lo, hi, p = boot(da, db, n); out.append((ds, a, b, d, lo, hi, p, len(n), note))
    print(f"{ds:10s} {a:22s} - {b:22s} {d:+6.2f} [{lo:+.2f}, {hi:+.2f}] p<{p:.0e} days={len(n)} {note}", flush=True)
for ds in ("ICEWS14", "ICEWS18"):
    e = pickle.load(open(f"closure_ensemble__arrays__ensemble_{ds}.pkl", "rb")); days = e["test_q"][:, 3]
    o = np.argsort(days, kind="stable")
    ours_seeds = [day_sums(e[f"test_seed{k}"][o], days[o]) for k in range(4)]
    ours_mean = (np.mean([s[0] for s in ours_seeds], 0), ours_seeds[0][1]); ours_ens = day_sums(e["test_final"][o], days[o])
    for m in ("freqdiff", "nadex"):
        fs = sorted(glob.glob(f"bestofk_audit__arrays__{m}_{ds}_seed*.npz")); B = [bok(f) for f in fs]
        assert all((b[1] == ours_seeds[0][1]).all() for b in B), "day counts differ"
        bm = np.mean([b[0] for b in B], 0)
        row(ds, "ours (4-seed mean)", f"{m} ({len(B)}-seed mean)", ours_mean[0], bm, ours_mean[1])
        row(ds, "ours ens+newcomer", f"{m} ({len(B)}-seed mean)", ours_ens[0], bm, ours_ens[1])
        s1 = [100 * s[0].sum() / s[1].sum() for s in ours_seeds]; s2 = [100 * b[0].sum() / b[1].sum() for b in B]
        t = stats.ttest_ind(s1, s2, equal_var=False); print(f"   seed-level Welch: ours {np.mean(s1):.2f}±{np.std(s1, ddof=1):.2f} vs {m} {np.mean(s2):.2f}±{np.std(s2, ddof=1):.2f}, p={t.pvalue:.1e}")
    if ds == "ICEWS14":
        Z = np.load("work/dglcheck/lh/age/bl/cogntke_ICEWS14_seed2_best.npz"); cq = Z["test_query"].copy(); cq[:, 3] -= 1
        cg = {tuple(int(v) for v in k): 1 / r for k, r in zip(cq, Z["test_rank_ties_half"])}
        c = np.array([cg[tuple(int(v) for v in k)] for k in e["test_q"][o]]); dc = day_sums(c, days[o])
        row(ds, "ours (4-seed mean)", "CognTKE (seed 2)", ours_mean[0], dc[0], ours_mean[1])
for ds in ("ICEWS05-15",):
    B = pickle.load(open(f"work/dglcheck/lh/age/bl/blend_{ds}.pkl", "rb")); keys = np.array(B["keys"]); days = keys[:, 3]
    do, n = day_sums(np.asarray(B["ours"], float), days); df, _ = day_sums(np.asarray(B["freqdiff"], float), days)
    row(ds, "ours (seed in blend)", "FreqDiff (seed in blend)", do, df, n, "single seeds")
    Z = np.load("work/dglcheck/lh/age/bl/cogntke_ICEWS05-15_seed0_best.npz"); cq = Z["test_query"].copy()
    cg = {tuple(int(v) for v in k): 1 / r for k, r in zip(cq, Z["test_rank_ties_half"])}
    kk = [tuple(int(v) for v in k) for k in keys]; ok = np.array([k in cg for k in kk])
    if ok.mean() < 0.9:
        cq[:, 3] -= 1; cg = {tuple(int(v) for v in k): 1 / r for k, r in zip(cq, Z["test_rank_ties_half"])}; ok = np.array([k in cg for k in kk])
    c = np.array([cg.get(k, np.nan) for k in kk]); assert ok.all(), ok.mean()
    dc, _ = day_sums(c, days); row(ds, "ours (seed in blend)", "CognTKE (seed 0)", do, dc, n, "single seeds")
S = pickle.load(open("gdelt_stream_seed0.pkl", "rb"))["out"]["test"]["rr"]["full"]; S = np.asarray(S, float)
z = np.load("bestofk_audit__arrays__freqdiff_GDELT_seed1.npz"); nd = z["n"]; c = np.cumsum(nd); D = int(np.searchsorted(c, len(S))) + 1
assert c[D - 1] == len(S); daysg = np.repeat(np.arange(D), nd[:D]); dg, ng = day_sums(S, daysg)
Bg = [np.load(f) for f in sorted(glob.glob("bestofk_audit__arrays__freqdiff_GDELT_seed*.npz"))]
bg = np.mean([np.bincount(np.repeat(np.arange(len(b["n"])), b["n"]), weights=1.0 / b["FR"][0].astype(float))[:D] for b in Bg], 0)
row("GDELT", "ours (seed 0)", f"FreqDiff ({len(Bg)}-seed mean)", dg, bg, ng, f"first {D}/{len(nd)} days ({100*len(S)/nd.sum():.1f}% of questions)")
pickle.dump(out, open("sig_block.pkl", "wb"))
