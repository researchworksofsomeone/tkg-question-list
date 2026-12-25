"""Summary of the one-copy grid (run log #166): list gain (indep - strict) per dataset version and seed, by-day bootstrap CI."""
import json, os, numpy as np
B = "work/nng/work/data/raw/data/"; G = "work/fs/g/"
def days(v, n): a = np.loadtxt(B + v + f"/{n}.txt", dtype=np.int64)[:, :4]; return np.sort(np.concatenate([a[:, 3], a[:, 3]]))
for b in ("ICEWS14s", "ICEWS18", "ICEWS05-15", "WIKI", "YAGO"):
    for s in (0, 1):
        full = None
        for v in (b, b + "_one", b + "_del"):
            f = {a: G + f"{v}_{a}_{s}.json" for a in ("strict", "indep")}
            if not all(map(os.path.exists, f.values())): continue
            out = []; X = (("valid", ".rr.npy"), ("test", ".test_rr.npy")) if not v.endswith("_one") else (("valid", ".valid_rr_fix.npy"), ("test", ".test_rr_fix.npy"))   # one copy: corrected filter (refilter.py)
            for sp, ext in X:
                w = {a: np.load(p + ext) for a, p in f.items()}; r = {a: {sp: 100 * x.mean()} for a, x in w.items()}; d = w["indep"] - w["strict"]; t = days(v, sp); assert len(t) == len(d); u, dn = np.unique(t, return_inverse=True); I = np.random.default_rng(0).integers(0, len(u), (2000, len(u)))
                S, N = np.bincount(dn, d), np.bincount(dn); z = 100 * S[I].sum(1) / N[I].sum(1); out.append((r["strict"][sp], r["indep"][sp], 100 * d.mean(), *np.percentile(z, [2.5, 97.5])))
            if v == b: full = [o[2] for o in out]
            print(f"{v:16s} seed {s} |", " | ".join(f"{n} strict {o[0]:.2f} list {o[1]:.2f} gain {o[2]:+.2f} [{o[3]:.2f}, {o[4]:.2f}]" + (f" kept {100*o[2]/full[k]:.0f}%" if full and v != b else "") for k, (n, o) in enumerate(zip(("valid", "test"), out))))
