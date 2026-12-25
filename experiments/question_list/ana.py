import json,numpy as np,glob
L='work/lcl/live/logcl_question_list_seed0__'
D8=[1,4,5,12,17,19,27,114]; R={}
for a in('released','strict'):
    try: j=json.load(open(L+f'results__logcl_{a}_seed0.json')); z=np.load(L+f'arrays__logcl_{a}_seed0.npz')
    except FileNotFoundError: print(a,'not done'); continue
    print(a,'best epoch',j['best_epoch'],'valid %.4f'%j['valid'],'test',{k:round(100*v,2) if k!='n' else v for k,v in j['test'].items()},{k:v for k,v in j.items() if k not in('history','test','valid','best_epoch') and 'test' in k or 'strict' in k}); print(z.files)
    q=z['test_question']; R[a]=(1/z['test_rank'],q)
    for k in z.files:
        if k.endswith('rank'): x=1/z[k]; d=np.isin(q[:,1]%230,D8); print('  ',k,'all %.2f dup %.2f other %.2f'%(100*x.mean(),100*x[d].mean(),100*x[~d].mean()))
if len(R)==2:
    (a,q),(b,p)=R['released'],R['strict']; assert (q==p).all(); x=a-b; d=np.isin(q[:,1]%230,D8); t=q[:,3]; n=t.max()+1; I=np.random.default_rng(0).integers(0,n,(4000,n))
    for nm,m in(('all',np.ones(len(x),bool)),('8 double-stored',d),('other',~d)):
        S,W=np.bincount(t[m],x[m],n),np.bincount(t[m],minlength=n); z=S[I].sum(1)/W[I].sum(1); print('released - strict',nm,'%.2f [%.2f, %.2f]'%(100*x[m].mean(),*(100*np.percentile(z,[2.5,97.5]))))
    print('share of the gain in the 8: %.0f%%'%(100*x[d].sum()/x.sum()))
