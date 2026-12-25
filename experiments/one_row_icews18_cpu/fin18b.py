import numpy as np,sys
e=sys.argv[1]; L='work/lcl/liveM/listmodels2__arrays__retemp_i18_%s_seed0.npz'; NINE=None
def ld(f):
    z=np.load(f); q=z['test_question'].astype(int).copy(); q[:,3]=np.unique(q[:,3],return_inverse=True)[1]; return {tuple(k):v for k,v in zip(q.tolist(),100/z['test_rank'].astype(float))}
D=[ld(L%'released'),ld(L%'strict'),ld(f'R18/t{e}_released.npz'),ld(f'R18/t{e}_strict.npz')]; print('all one-row questions: %.2f %.2f gain %+.2f'%(np.mean(list(D[2].values())),np.mean(list(D[3].values())),np.mean(list(D[2].values()))-np.mean(list(D[3].values()))))
K=sorted(set.intersection(*map(set,D))); q=np.array(K); X=np.array([[d[k] for k in K] for d in D]); n=q[:,3].max()+1; c=np.bincount(q[:,3],minlength=n); S=np.array([np.bincount(q[:,3],x,n) for x in X]); I=np.random.default_rng(0).integers(0,n,(10000,n)); B=S[:,I].sum(2)/c[I].sum(1)
f=lambda v:np.array([v[0]-v[1],v[2]-v[3],v[0]-v[1]-v[2]+v[3],100*(1-(v[2]-v[3])/(v[0]-v[1]))]); print('matched',len(K),X.mean(1).round(2)); [print(a,'%+.2f [%.2f, %.2f]'%(p,*np.percentile(b,[2.5,97.5]))) for a,p,b in zip(('gain original (30 epochs)','gain one-row','difference','% gone'),f(X.mean(1)),f(B))]
