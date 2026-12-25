"""Distribution-free version of the best-of-K selection bound .
For ANY K identically distributed day scores with mean mu_d and sd sigma_d, whatever their dependence,
E[max_k f_dk] <= mu_d + sigma_d * sqrt(K-1)   (Arnold & Groeneveld 1979; tight for a two-point law).
So gain(K) <= A * sqrt(K-1), with A = sum_d n_d sigma_d / N, and closing a gap Delta needs K >= 1 + (Delta/A)^2.
sigma_d is taken at its one-sided 95% chi-square upper limit from the 20 samples (conservative)."""
import glob, numpy as np
from scipy import stats
PUB = {("freqdiff", "ICEWS14"): 50.9, ("freqdiff", "ICEWS18"): 36.9, ("freqdiff", "GDELT"): 25.0,
       ("nadex", "ICEWS14"): 49.03, ("nadex", "ICEWS18"): 36.84}
print("model    set      seed  repro  pub   Delta   A(sd-up)  measured gain@20  bound@20   K needed: Gaussian   distribution-free")
for (m, ds), pub in PUB.items():
    for f in sorted(glob.glob(f"bestofk_audit__arrays__{m}_{ds}_seed*.npz")):
        z = np.load(f); n = z["n"]; d = np.repeat(np.arange(len(n)), n); R = 1.0 / z["FR"].astype(float)   # (20, N)
        F = np.stack([np.bincount(d, weights=r) / n for r in R])            # (20, D) day MRR per sample
        k = F.shape[0]; sd = F.std(0, ddof=1); sd_up = sd * np.sqrt((k - 1) / stats.chi2.ppf(0.05, k - 1))
        N = n.sum(); A = (n * sd_up).sum() / N; A0 = (n * sd).sum() / N
        base = 100 * (n * F.mean(0)).sum() / N; best = 100 * (n * F.max(0)).sum() / N
        delta = pub - base
        kg = np.exp((delta / 100) ** 2 / (2 * (A0) ** 2)); kd = 1 + ((delta / 100) / A) ** 2
        print(f"{m:8s} {ds:8s} {f.split('seed')[-1][:-4]:5s} {base:6.2f} {pub:5.2f} {delta:6.2f}  {100*A:7.3f}   {best-base:6.2f}         {100*A*np.sqrt(k-1):6.2f}    {kg:10.1e}        {kd:10.0f}")
