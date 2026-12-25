"""Where does the list's remaining gain on one-row ICEWS18 sit? LogCL and Re-Temp, seed 0, saved GPU scores."""
import numpy as np; from collections import defaultdict
LM='results/list_models/'; G='work/gpu/'; O18='work/ctl/LogCL/data/ICEWS14s/'; I18='work/lcl/LogCL/data/ICEWS18/'; NR=256
def load(f): 
    z=np.load(f); k=[x for x in z.files]; q=z['test_question'] if 'test_question' in k else z['question']; r=z['test_rank'] if 'test_rank' in k else z['rank']; return q,100/r
S={'LogCL':(LM+'listmodels3__arrays__logcl_i18_%s_seed0.npz',G+'listcontrols_logcl__arrays__logcl_one18_%s_seed0.npz'),'Re-Temp':(LM+'listmodels2__arrays__retemp_i18_%s_seed0.npz',G+'listcontrols_retemp__arrays__retemp_one18_%s_seed0.npz')}
z=np.load(S['LogCL'][1]%'strict'); print({k:z[k].shape for k in z.files}, z[[k for k in z.files if 'question' in k][0]][:2])
one=[np.loadtxt(O18+n+'.txt',dtype=np.int64)[:,:4] for n in('train','valid','test')]; hist=np.concatenate(one[:2])
seen=set(map(tuple,np.concatenate([hist[:,:3],np.c_[hist[:,2],hist[:,1]+NR,hist[:,0]]]).tolist())); pair=set(map(tuple,np.concatenate([hist[:,[0,2]],hist[:,[2,0]]]).tolist()))
def boot(e,t,B=2000):
    n=t.max()+1; c=np.bincount(t,minlength=n); s=np.bincount(t,e,n); I=np.random.default_rng(0).integers(0,n,(B,n)); return np.percentile(s[I].sum(1)/np.maximum(c[I].sum(1),1),[2.5,97.5])
for m,(a,b) in S.items():
    qo,ro=load(a%'released'); _,so=load(a%'strict'); q,r=load(b%'released'); q2,s=load(b%'strict'); assert (q==q2).all(); g=r-s; t=np.unique(q[:,3],return_inverse=True)[1]
    d=defaultdict(set); su=defaultdict(set)
    for h,x,o,k in q[:,:4].tolist(): dr=x>=NR; d[k,dr].add((h,o)); su[k,dr].add(h)
    rev=np.array([(o,h) in d[k,x>=NR] for h,x,o,k in q[:,:4].tolist()]); on=np.array([o in su[k,x>=NR] for h,x,o,k in q[:,:4].tolist()])
    ps=np.array([(h,o) in pair for h,x,o,k in q[:,:4].tolist()]); inv=q[:,1]>=NR
    print('\n==',m,'one-row gain %.2f'%g.mean(),boot(g,t).round(2),'original %.2f'%(ro-so).mean())
    for nm,w in (('reverse asked',rev),('answer on list, reverse not asked',on&~rev),('answer not on list',~on),('pair seen before',ps),('pair new',~ps),('forward',~inv),('inverse',inv)):
        print(f"  {nm:36s} share {100*w.mean():5.1f}%  with {r[w].mean():6.2f} without {s[w].mean():6.2f}  gain {g[w].mean():+.2f} {boot(g[w],t[w]).round(2)}  part of the gain {100*g[w].sum()/g.sum():.0f}%")
    # matched questions: same day, subject, relation, object in both tests
    key={tuple(x):i for i,x in enumerate(qo[:,:4].tolist())}; ix=np.array([key.get(tuple(x),-1) for x in q[:,:4].tolist()]); w=ix>=0; eo=(ro-so)[ix[w]]; e=g[w]; T=np.unique(t[w],return_inverse=True)[1]
    n=T.max()+1; I=np.random.default_rng(0).integers(0,n,(4000,n)); A,Bb=np.bincount(T,eo,n)[I].sum(1),np.bincount(T,e,n)[I].sum(1); print('  matched',w.sum(),'original %+.2f one-row %+.2f gone %.0f%%'%(eo.mean(),e.mean(),100*(1-e.mean()/eo.mean())),np.percentile(100*(1-Bb/A),[2.5,97.5]).round(0))
    rr=qo[:,:4]; dd=defaultdict(set)
