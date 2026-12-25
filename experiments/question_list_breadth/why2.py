import numpy as np; from collections import defaultdict
exec(open('why.py').read().split("for m,(a,b)")[0].split("z=np.load(S")[0]); NE=23033
def boot(e,t,B=2000):
    n=t.max()+1; c=np.bincount(t,minlength=n); s=np.bincount(t,e,n); I=np.random.default_rng(0).integers(0,n,(B,n)); return np.percentile(s[I].sum(1)/np.maximum(c[I].sum(1),1),[2.5,97.5]).round(2)
D='work/nng/work/data/raw/data/ICEWS18_one/test.txt'; a=np.loadtxt(D,dtype=np.int64)[:,:4]; a[:,3]=np.unique(a[:,3],return_inverse=True)[1]; b=a[:,[2,1,0,3]].copy(); b[:,1]+=NR; q=np.concatenate([a,b]); q=q[np.argsort(q[:,3],kind='stable')]
def strata(q):
    d,su=defaultdict(set),defaultdict(set)
    for h,x,o,k in q.tolist(): d[k,x>=NR].add((h,o)); su[k,x>=NR].add(h)
    rev=np.array([(o,h) in d[k,x>=NR] for h,x,o,k in q.tolist()]); on=np.array([o in su[k,x>=NR] for h,x,o,k in q.tolist()]); return rev,on
rev,on=strata(q); t=q[:,3]
for sd in (0,1):
    r,s=[100*np.load(f'work/fs/g/ICEWS18_one_{x}_{sd}.json.test_rr_fix.npy') for x in('indep','strict')]; g=r-s; print('small network seed',sd,'with %.2f without %.2f gain %.2f'%(r.mean(),s.mean(),g.mean()))
    for n,w in(('reverse asked',rev),('on list, reverse not asked',on&~rev),('not on list',~on)): print('   %-28s %5.1f%% with %.2f without %.2f gain %+.2f %s'%(n,100*w.mean(),r[w].mean(),s[w].mean(),g[w].mean(),boot(g[w],t[w])))
# LogCL on one-row ICEWS14 for comparison, both arms
import glob
print([f.split('/')[-1] for f in glob.glob('work/lcl/live*/*one*arrays*npz')+glob.glob('work/lcl/live*/*arrays*one*npz')][:12])
for f in ('listcontrols_logcl__results__logcl_one18_released_seed0','listcontrols_logcl__results__logcl_one18_strict_seed0'):
    import json; j=json.load(open(f+'.json')); print(f[-20:],[round(100*h['valid']['half_mrr'],1) if isinstance(h['valid'],dict) else round(100*h['valid'],1) for h in j['history']][::3], j.get('test_strict_scoring',{}).get('half_mrr') if isinstance(j.get('test_strict_scoring'),dict) else '')
