import numpy as np
S8=[1,4,5,12,17,19,27,114]; D='work/nng/work/data/raw/data/ICEWS14s_one/'; te=np.loadtxt(D+'test.txt',dtype=np.int64)[:,:4]; te[:,3]=np.searchsorted(np.unique(te[:,3]),te[:,3])
b=te[:,[2,1,0,3]].copy(); b[:,1]+=230; Q=np.concatenate([te,b]); Q=Q[np.argsort(Q[:,3],kind='stable')]; key={tuple(q):i for i,q in enumerate(Q.tolist())}
z=np.load('live2b/logcl_part2b__arrays__logcl_one_released_seed0.npz'); x=np.full(len(Q),np.nan); x[[key[tuple(v)] for v in z['test_question'].tolist()]]=1/z['test_rank']; assert not np.isnan(x).any()
n=31; I=np.random.default_rng(0).integers(0,n,(4000,n)); d8=np.isin(Q[:,1]%230,S8)
for a in('strict','indep'):
    for k in(0,1):
        y=np.load(f'work/fs/g/ICEWS14s_one_{a}_{k}.json.test_rr_fix.npy'); assert len(y)==len(Q); d=x-y; s=np.bincount(Q[:,3],d,n); w=np.bincount(Q[:,3],minlength=n); c=s[I].sum(1)/w[I].sum(1)
        print(a,k,'small %.2f'%(100*y.mean()),'LogCL-small %+.2f [%.2f, %.2f]'%(100*d.mean(),*(100*np.percentile(c,[2.5,97.5]))),'corr %.2f'%np.corrcoef(x,y)[0,1],'8 %+.2f other %+.2f'%(100*d[d8].mean(),100*d[~d8].mean()))
