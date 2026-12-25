import numpy as np,json,os,glob
S8=[1,4,5,12,17,19,27,114]; R={}; D='liveL/listmodels__'
for f in sorted(glob.glob(D+'arrays__*.npz')):
    u=os.path.basename(f)[len('listmodels__arrays__'):-4]; j=json.load(open(D+f'results__{u}.json')); z=np.load(f)
    if not R: print('arrays:',z.files)
    kq=[k for k in z.files if k.startswith('test') and 'question' in k and 'strict' not in k][0]
    kr=[k for k in z.files if k.startswith('test') and 'rank' in k and 'strict' not in k][0]
    q=z[kq]; x=1/z[kr]; m=np.isin(q[:,1]%230,S8); R[u]=(q,x)
    ks=[k for k in z.files if 'strict' in k and 'rank' in k]
    print(u,'best',j['best_epoch'],'of',j['epochs'],'valid %.2f test %.2f (json %.2f) | 8: %.2f other %.2f'%(100*j['valid'],100*x.mean(),100*j['test']['half_mrr'],100*x[m].mean(),100*x[~m].mean()),'| list removed at test only %.2f'%(100*(1/z[ks[0]]).mean()) if ks else '')
I=np.random.default_rng(0).integers(0,31,(4000,31))
for a in sorted(R):
    if '_released_' not in a: continue
    for arm in ('strict','onedir'):
        b=a.replace('_released_',f'_{arm}_')
        if b not in R: continue
        q,x=R[a]; assert (q==R[b][0]).all(); d=x-R[b][1]; m8=np.isin(q[:,1]%230,S8); t=np.unique(q[:,3],return_inverse=True)[1]; assert t.max()==30
        for nm,m in (('all',m8|~m8),('8',m8),('other',~m8)):
            s,w=np.bincount(t[m],d[m],31),np.bincount(t[m],minlength=31); c=s[I].sum(1)/w[I].sum(1); print(a,'-',arm,nm,'%+.2f [%.2f, %.2f]'%(100*d[m].mean(),*(100*np.percentile(c,[2.5,97.5]))))
        print('  share of the gain in the 8: %.0f%%'%(100*d[m8].sum()/d.sum()))
