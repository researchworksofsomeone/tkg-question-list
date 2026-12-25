import numpy as np,json,os
L='live2b/logcl_part2b__'; S8=[1,4,5,12,17,19,27,114]
R={}
for u in ('one_released_seed0','one_strict_seed0','cl_released_seed0','cl_strict_seed0','orig_released_seed1','orig_strict_seed1'):
    f=L+f'arrays__logcl_{u}.npz'
    if not os.path.exists(f): continue
    j=json.load(open(L+f'results__logcl_{u}.json')); z=np.load(f); q=z['test_question']; d=np.isin(q[:,1]%230,S8); x=1/z['test_rank']; R[u]=(q,x)
    print(u,'best ep',j['best_epoch'],'of',j['epochs'],'valid %.2f'%(100*j['valid']),'test %.2f'%(100*x.mean()),'| 8: %.2f other %.2f'%(100*x[d].mean(),100*x[~d].mean()),'| list removed at test only %.2f'%(100*(1/z['test_strict_scoring_rank']).mean()) if 'test_strict_scoring_rank' in z.files else '')
n=31; I=np.random.default_rng(0).integers(0,n,(4000,n))
for a,k in (('one',0),('cl',0),('orig',1)):
    A,B=f'{a}_released_seed{k}',f'{a}_strict_seed{k}'
    if A in R and B in R:
        q,x=R[A]; assert (q==R[B][0]).all(); d=x-R[B][1]
        for nm,m in (('all',np.ones(len(q),bool)),('8',np.isin(q[:,1]%230,S8)),('other',~np.isin(q[:,1]%230,S8))):
            s,w=np.bincount(q[m,3],d[m],n),np.bincount(q[m,3],minlength=n); b=s[I].sum(1)/w[I].sum(1); print(a,nm,'released-strict %+.2f [%.2f, %.2f]'%(100*d[m].mean(),*(100*np.percentile(b,[2.5,97.5]))))
