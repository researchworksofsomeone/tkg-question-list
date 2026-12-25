import numpy as np
F='results/list_controls/refix/logcl_'; L=lambda u:np.load(F+u+'.npz'); I=None
def ci(num,den,t,T):
    I=np.random.default_rng(1).integers(0,T,(4000,T)); a,b=(np.bincount(t,v,T)[I].sum(1) for v in(num,den)); return '%.2f [%.2f, %.2f]'%(num.sum()/den.sum(),*np.percentile(a/b,[2.5,97.5]))
A,B=L('one18_released_seed0'),L('one18_strict_seed0'); q=A['question'].astype(int); assert (q==B['question']).all(); print('one-row questions',len(q),'relmax',q[:,1].max())
NR=256; d=100*(1/A['ours']-1/B['ours']); f=q[:,1]<NR
r=q[f]; pairs={(s,o,t) for s,_,o,t in r.tolist()}
rows=[(s,o,t) if g else (o,s,t) for (s,_,o,t),g in zip(q.tolist(),f)]; rev=np.array([(o,s,t) in pairs for s,o,t in rows])
O,P=L('i18_released_seed0'),L('i18_strict_seed0'); q0=O['question'].astype(int); d0=100*(1/O['ours']-1/P['ours'])
print('days',np.unique(q[:,3])[[0,-1]],np.unique(q0[:,3])[[0,-1]])
key={tuple(x):i for i,x in enumerate(q0.tolist())}; ix=np.array([key.get(tuple(x),-1) for x in q.tolist()]); sh=ix>=0
print('shared',sh.sum(),'gain orig %.2f one-row %.2f'%(d0[ix[sh]].mean(),d[sh].mean()))
t=np.unique(q[:,3],return_inverse=True)[1]; T=t.max()+1; one=np.ones(len(q))
tr=np.loadtxt('work/nng/work/data/raw/data/ICEWS18/relation2id.txt',dtype=str,delimiter='\t',usecols=0); N=("Consult","Make a visit","Host a visit","Engage in negotiation","Sign formal agreement","Discuss by telephone","Meet at a 'third' location","Provide military protection or peacekeeping","Receive deployment of peacekeepers"); ids=[i for i,x in enumerate(tr) if x.replace('_',' ') in N]; print('nine ids',len(ids)); nine=np.isin(q[:,1]%NR,ids)
for nm,m in(('all one-row',one>0),('shared',sh)):
    print(nm,'reverse still asked %.1f%%'%(100*rev[m].mean()),'share of gain',ci(d[m]*rev[m],d[m],t[m],T),'| of rev questions outside nine %.0f%%, gain there outside nine %.0f%%'%(100*(~nine[m&rev]).mean(),100*d[m&rev&~nine].sum()/d[m&rev].sum()))
    for k,g in(('rev',rev),('no rev',~rev)): j=m&g; print('  ',k,j.sum(),'one-row gain',ci(d[j],one[j],t[j],T),'original gain %.2f'%d0[ix[j&sh]].mean())
