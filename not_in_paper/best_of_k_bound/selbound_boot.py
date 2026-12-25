"""Distribution-free K-needed bound with sigma_d's 95% upper limit from (a) the chi-square(19) normal-theory limit
(as in the paper) and (b) a nonparametric bootstrap (2000 resamples of the 20 samples per day, 95th percentile of the
per-day sd), so no normality enters. Run inside the dumps folder."""
import glob, numpy as np
from scipy import stats
PUB = {("freqdiff", "ICEWS14"): 50.9, ("freqdiff", "ICEWS18"): 36.9, ("freqdiff", "GDELT"): 25.0,
       ("nadex", "ICEWS14"): 49.03, ("nadex", "ICEWS18"): 36.84}
rng = np.random.default_rng(0)
print("model     set       seed   Delta  A_chi2  A_boot  K_chi2  K_boot")
for (m, ds), pub in PUB.items():
    for f in sorted(glob.glob(f"bestofk_audit__arrays__{m}_{ds}_seed*.npz")):
        z = np.load(f); n = z["n"]; d = np.repeat(np.arange(len(n)), n); R = 1.0 / z["FR"].astype(float)
        F = np.stack([np.bincount(d, weights=r) / n for r in R]); k = F.shape[0]; N = n.sum()
        sd = F.std(0, ddof=1); up_c = sd * np.sqrt((k - 1) / stats.chi2.ppf(0.05, k - 1))
        B = np.stack([F[rng.integers(0, k, k)].std(0, ddof=1) for _ in range(2000)]); up_b = np.percentile(B, 95, axis=0)
        base = 100 * (n * F.mean(0)).sum() / N; delta = (pub - base) / 100
        Ac, Ab = (n * up_c).sum() / N, (n * up_b).sum() / N
        print(f"{m:9s} {ds:9s} {f.split('seed')[-1][:-4]:6s} {100*delta:5.2f}  {100*Ac:6.3f}  {100*Ab:6.3f}  {1+(delta/Ac)**2:6.0f}  {1+(delta/Ab)**2:6.0f}")
