import sys,numpy as np
ds=sys.argv[1]; h=np.fromfile(ds+'.fbin',np.int32,6); X=np.fromfile(ds+'.fbin',np.int32,offset=24).reshape(-1,4); n,NE,NR,T0,TR,V0=[int(x) for x in h]; NN=np.int64
key=lambda t,s,r,o:((t.astype(NN)*NE+s)*NR+r)*NE+o
t,s,r,o=X.T; K=key(t,s,r,o); order=np.argsort(K); KS=K[order]; tr=t<=TR
pk=lambda a,b:(t.astype(NN)*NE+a)*NE+b
P=np.sort(pk(s,o)); has=np.isin(pk(o,s),P)
def partner(m,idx):                                  # row number of (o, m, s) on the same step, or -1
    k=key(t[idx],o[idx],np.full(len(idx),m),s[idx]); j=np.searchsorted(KS,k); j[j>=n]=n-1; return np.where(KS[j]==k,order[j],-1)
mir={}
for a in range(NR):
    I=np.flatnonzero((r==a)&tr)
    if len(I)<20: continue
    H=I[has[I]]; 
    if len(H)/len(I)<.5: continue
    v=[(partner(b,H)>=0).sum()/len(I) for b in range(NR)]; b=int(np.argmax(v)); 
    if v[b]>=.5: mir[a]=(b,round(float(v[b]),3))
print(ds,'relations mirrored at 0.5 or more:',mir,flush=True)
E=[]
for a,(b,_) in mir.items():
    I=np.flatnonzero((r==a)&has); p=partner(b,I); w=(p>=0)&(p!=I); E.append(np.c_[I[w],p[w]])
E=np.concatenate(E); E=np.unique(np.sort(E,1),axis=0); rng=np.random.default_rng(163); E=E[rng.permutation(len(E))]; c=rng.random(len(E))<.5; keep=np.ones(n,bool)
for (i,j),f in zip(E.tolist(),c.tolist()):
    if keep[i] and keep[j]: keep[i if f else j]=False
rng=np.random.default_rng(164); free=np.flatnonzero(~has); sp=np.where(t<=TR,0,np.where(t<T0,1,2)); kd=np.ones(n,bool)
for z in (0,1,2):
    k=(~keep&(sp==z)).sum(); f=free[sp[free]==z]; d=rng.choice(f,min(k,len(f)),replace=False); kd[d]=False; print('split',z,'rows',(sp==z).sum(),'dropped',k,'control dropped',len(d))
for nm,k in (('one50',keep),('del50',kd)):
    Y=X[k]; assert len(np.unique(Y[:,0]))==len(np.unique(t)); 
    with open(f'{ds}_{nm}.fbin','wb') as f: np.array([len(Y),NE,NR,T0,TR,V0],np.int32).tofile(f); Y.tofile(f)
    X[~k].tofile(f'{ds}_{nm}.drop')
