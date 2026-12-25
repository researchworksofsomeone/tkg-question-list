"""ICEWS18, Re-Temp seed 0: list gain on the same questions, original lists against one-row lists; weights trained on original data in both cases."""
import numpy as np
L='work/lcl/liveN/listmodels3__arrays__logcl_i18_%s_seed0.npz'
def ld(f):
    z=np.load(f); q=z['test_question'].astype(int).copy(); q[:,3]=np.unique(q[:,3],return_inverse=True)[1]; return {tuple(k):v for k,v in zip(q.tolist(),100/z['test_rank'].astype(float))}
D=[ld(L%'released'),ld(L%'strict'),ld('R18/lw_released.npz'),ld('R18/lw_strict.npz')]; K=sorted(set.intersection(*map(set,D))); q=np.array(K); X=np.array([[d[k] for k in K] for d in D]); n=q[:,3].max()+1
print([len(d) for d in D],'matched',len(K),'days',n); c=np.bincount(q[:,3],minlength=n); S=np.array([np.bincount(q[:,3],x,n) for x in X]); I=np.random.default_rng(0).integers(0,n,(10000,n)); B=S[:,I].sum(2)/c[I].sum(1)
f=lambda v:np.array([v[0]-v[1],v[2]-v[3],v[0]-v[1]-v[2]+v[3]]); print(X.mean(1).round(2)); [print(a,'%+.2f [%.2f, %.2f]'%(p,*np.percentile(b,[2.5,97.5]))) for a,p,b in zip(('gain original','gain one-row lists','difference'),f(X.mean(1)),f(B))]
