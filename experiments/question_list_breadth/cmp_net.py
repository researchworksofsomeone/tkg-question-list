import numpy as np,sys
for a in sys.argv[1:]:
    d,s=a.split(':'); x,y=[np.load(f'net_{d}_{k}_{s}.npz') for k in('indep','strict')]; assert (x['day']==y['day']).all(); e=100*(x['rr'].astype(float)-y['rr']); t=np.unique(x['day'],return_inverse=True)[1]; n=t.max()+1; I=np.random.default_rng(0).integers(0,n,(4000,n)); c=np.bincount(t); S=np.bincount(t,e); q=np.percentile(S[I].sum(1)/c[I].sum(1),[2.5,97.5]); print(d,'seed',s,'without %.2f with %.2f gain %+.2f [%.2f, %.2f] questions %d steps %d'%(100*y['rr'].mean(),100*x['rr'].mean(),e.mean(),*q,len(e),n))
