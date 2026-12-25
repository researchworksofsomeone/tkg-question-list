import pickle, sys, numpy as np
ds = sys.argv[1]
C = pickle.load(open(f"cands_{ds}_seed1.pkl","rb")); e = pickle.load(open(f"closure_ensemble__arrays__ensemble_{ds}.pkl","rb"))
q, W, rr = e["test_q"], e["test_witness"], e["test_seed1"]
cand = {tuple(int(v) for v in x[:4]): x[4] for x in C["test_cand"]}
kk = [tuple(int(v) for v in x) for x in q]
inc = np.array([k[2] in set(cand[k].tolist()) for k in kk])
B = pickle.load(open(f"work/dglcheck/lh/age/bl/blend_{ds}.pkl","rb"))
fd = {tuple(int(v) for v in k): r for k, r in zip(B["keys"], B["freqdiff"])}
f = np.array([fd.get(k, np.nan) for k in kk]); c = np.full(len(kk), np.nan)
if ds == "ICEWS14":
    Z = np.load("work/dglcheck/lh/age/bl/cogntke_ICEWS14_seed2_best.npz"); cq = Z["test_query"].copy(); cq[:,3] -= 1
    cg = {tuple(int(v) for v in k): 1/r for k, r in zip(cq, Z["test_rank_ties_half"])}; c = np.array([cg.get(k, np.nan) for k in kk])
print(ds, "joined FreqDiff", np.isfinite(f).mean(), "CognTKE", np.isfinite(c).mean(), "| mean candidates", np.mean([len(cand[k]) for k in kk]))
names = {3:"W3",2:"W2",1:"W1",0:"W0",-1:"Wn"}
print(f"overall recall {100*inc.mean():.1f}% (= oracle-within-closure MRR)")
print("level share recall missed%all | on missed: ours FreqDiff CognTKE | ours on included")
for l in (3,2,1,0,-1):
    m = W == l; mm = m & ~inc
    if not m.any(): continue
    print(f"{names[l]:3s} {100*m.mean():5.1f} {100*inc[m].mean():6.1f} {100*mm.mean():6.2f} | {100*rr[mm].mean():6.2f} {100*np.nanmean(f[mm]):6.2f} {100*np.nanmean(c[mm]) if np.isfinite(c[mm]).any() else float('nan'):6.2f} | {100*rr[m&inc].mean():6.2f}")
mm = ~inc
best = np.nanmax(np.vstack([f, c]), 0)
print(f"ALL missed {100*mm.mean():.2f}%: ours {100*rr[mm].mean():.2f}, FreqDiff {100*np.nanmean(f[mm]):.2f}, CognTKE {100*np.nanmean(c[mm]):.2f}; "
      f"cost of exclusion vs best baseline on those questions: {100*(np.nanmean(best[mm])-rr[mm].mean())*mm.mean():+.2f} total MRR")
