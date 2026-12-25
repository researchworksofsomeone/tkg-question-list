import sys,json,numpy as np; sys.path.insert(0,"work")
from scipy import stats
from huggingface_hub import download_bucket_files
B=os.environ["HF_BUCKET"]; t=os.environ["HF_TOKEN"]; rng=np.random.default_rng(0); worst=0
print("model seed single best20 closed% Delta A_chi2 A_boot K_chi2 K_boot max|pred-meas|")
for m,pub in (("freqdiff",54.7),("nadex",52.17)):
    for s in (1,2,3):
        f=f"{m}_ICEWS05-15_seed{s}.npz"; download_bucket_files(B,files=[(f"bestofk0515_{m}_seed{s}/arrays/{f}",f)],token=t); z=np.load(f)
        n=z["n"]; d=np.repeat(np.arange(len(n)),n); F=np.stack([np.bincount(d,weights=1/r.astype(float))/n for r in z["FR"]]); k=len(F); N=n.sum()
        sd=F.std(0,ddof=1); uc=sd*np.sqrt((k-1)/stats.chi2.ppf(.05,k-1)); ub=np.percentile(np.stack([F[rng.integers(0,k,k)].std(0,ddof=1) for _ in range(1000)]),95,axis=0)
        base=100*(n*F.mean(0)).sum()/N; D=(pub-base)/100; Ac,Ab=(n*uc).sum()/N,(n*ub).sum()/N
        u=list(json.load(open(f"{m}_{s}_{m}_units.json")).values())[0]; e=max(abs(v["pred"]-v["meas"]) for v in u["law"].values()); worst=max(worst,e); assert abs(base-u["single_mean"])<1e-3
        print(f"{m} {s} {base:.2f} {u['best_of_k']['20']:.2f} {100*u['gap_closed']['20']:.1f} {100*D:.2f} {100*Ac:.3f} {100*Ab:.3f} {1+(D/Ac)**2:.0f} {1+(D/Ab)**2:.0f} {e:.3f}")
print("max",worst)
