"""Time shift check: calibrate each witness cell on the most recent fraction of valid days only (#118)."""
import os, sys, types, pickle, numpy as np
os.environ["FULL"] = "1"
exec(open("work/dglcheck/conf/wsets.py").read().split('if __name__')[0])
name = sys.argv[1]
d = pickle.load(open(f"work/dglcheck/conf/ens_{name}.pkl", "rb")); D = ev.load_dataset(raw, name); NE = D["NE"]
lv, av = witness(D, np.asarray(d["valid_q"])); lt, at = witness(D, np.asarray(d["test_q"]))
F = np.load(f"work/dglcheck/conf/full_{name}.npz") if os.path.exists(f"work/dglcheck/conf/full_{name}.npz") else None
rr_v, rr_t = d["valid_final"], d["test_final"]
rv = F["valid_rank_full"] if F is not None else np.where(rr_v > 0, 1 / np.maximum(rr_v, 1e-12), np.inf)
rt = F["test_rank_full"] if F is not None else np.where(rr_t > 0, 1 / np.maximum(rr_t, 1e-12), np.inf)
tv = np.asarray(d["valid_q"])[:, 3]
for frac in (1.0, 0.5, 0.25):
    cut = np.quantile(np.unique(tv), 1 - frac)
    m = tv >= cut
    q = {g: qhat(rv[m & (lv == g)], 0.1) for g in (3, 2, 1, 0, -1)}
    Q = np.array([q[g] for g in lt]); cov = rt <= Q; size = np.minimum(Q, NE)
    print(f"{name} recent {frac:.2f} of valid days: cov {cov.mean():.3f} mean {size.mean():.0f} median {np.median(size):.0f} | "
          + " ".join(f"W{k if k >= 0 else 'n'} {cov[lt == k].mean():.2f}/{np.median(size[lt == k]):.0f}" for k in (3, 2, 1, 0, -1)), flush=True)
