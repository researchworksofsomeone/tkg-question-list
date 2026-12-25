"""Independent recomputation, three parts, run separately: python3 -I r16.py seeds|order|breadth (reads local copies under work)."""
import sys
import os; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, glob
L=''; LC=L+'results/list_controls/'; LM=L+'results/list_models/'; D='work/nng/work/data/raw/data/'
def one(name):
    g=sorted(set(glob.glob(LC+f'*arrays__{name}.npz')+glob.glob(LM+f'*arrays__{name}.npz')))
    if not g: return None
    z=np.load(g[0]); q=z['test_question'].astype(int).copy(); q[:,3]=np.unique(q[:,3],return_inverse=True)[1]; return q,100/z['test_rank'].astype(float)
def ci(num,den,t,B=4000):
    n=t.max()+1; I=np.random.default_rng(1).integers(0,n,(B,n)); a=np.bincount(t,num,n)[I].sum(1); b=np.bincount(t,den.astype(float),n)[I].sum(1); return np.percentile(a/b,[2.5,97.5]).round(2)
def rows(p): return np.unique(np.loadtxt(p,dtype=np.int64,usecols=(0,1,2,3)),axis=0)
def nine(ds,NR,th=.9):
    tr=rows(D+ds+'/train.txt'); NE=30000; K=lambda s,r,o,t:(((t*NE+s)*NE+o)*NR+r)
    # best mirror by single relation
    from collections import defaultdict
    P=defaultdict(list); c=np.bincount(tr[:,1],minlength=NR)
    for s,r,o,t in tr.tolist(): P[s,o,t].append(r)
    H=defaultdict(int)
    for s,r,o,t in tr.tolist():
        for y in P.get((o,s,t),()): H[r,y]+=1
    b=np.zeros(NR)
    for (r,y),h in H.items(): b[r]=max(b[r],h/c[r])
    return np.flatnonzero((b>=th)&(c>=20)),b,c
def srev(q,NR):
    NE=30000; inv=(q[:,1]>=NR).astype(int); f=lambda a,b:((q[:,3]*2+inv)*NE+a)*NE+b
    rev=np.isin(f(q[:,2],q[:,0]),f(q[:,0],q[:,2])); g=lambda a:(q[:,3]*2+inv)*NE+a; return rev,np.isin(g(q[:,2]),g(q[:,0]))

if sys.argv[1]=="seeds":
    info={}
    for d,ds,NR in(('orig','ICEWS14s',230),('i18','ICEWS18',256),('i0515','ICEWS05-15',251),('gdelt','GDELT',240)):
        if not os.path.exists(D+ds): print('no',ds); continue
        N,b,c=nine(ds,NR)
        for m in('logcl','retemp'):
            gs=[]
            for s in(0,1,2):
                pre=[f'{m}_{d}_released_seed{s}',f'{m}_{d}_strict_seed{s}']
                if d=='orig' and m=='logcl' and one(pre[0]) is None: pre=[f'logcl_released_seed{s}',f'logcl_strict_seed{s}']
                x,y=one(pre[0]),one(pre[1])
                if x is None or y is None: print(m,d,s,'missing',x is None,y is None); continue
                q,a=x; q2,e=y; assert (q==q2).all(); g=a-e; k=np.isin(q[:,1]%NR,N); rev,on=srev(q,NR)
                blk=q[:,3]//24 if d=='gdelt' else q[:,3]
                print(m,d,s,'%.2f %.2f %+.2f'%(a.mean(),e.mean(),g.mean()),ci(g,np.ones(len(g)),blk),'nine %.1f%%q %.0f%% loss'%(100*k.mean(),100*g[k].sum()/g.sum()),'>=.5 rels %.0f%%'%(100*g[b[q[:,1]%NR]>=.5].sum()/g.sum()),'rev %.0f%% %+.2f other %+.2f'%(100*rev.mean(),g[rev].mean(),g[~rev].mean()),'other-on %+.2f other-off %+.2f'%(g[~rev&on].mean(),g[~rev&~on].mean()))

if sys.argv[1]=="order":
    def one(name):
        alt=name.replace('logcl_orig_','logcl_') if name.endswith(('released_seed0','strict_seed0')) else name
        g=[]
        for nm in (name,alt):
            for p in (LC,LM,'work/lcl/*/'): g+=glob.glob(p+f'*arrays__{nm}.npz')
        z=np.load(g[0]); q=z['test_question'].astype(int).copy(); q[:,3]=np.unique(q[:,3],return_inverse=True)[1]; return q,100/z['test_rank'].astype(float)
    N,b,c=nine('ICEWS14s',230); T=None
    G={}
    for m in('logcl','retemp'):
        for s in(0,1,2):
            q,a=one(f'{m}_orig_released_seed{s}'); q2,e=one(f'{m}_orig_strict_seed{s}'); assert (q==q2).all(); g=a-e; k=np.isin(q[:,1]%230,N); rev,on=srev(q,230); G[m,s]=(a,e)
            print(m,s,'%.2f %.2f %+.2f'%(a.mean(),e.mean(),g.mean()),'nine %.0f%%'%(100*g[k].sum()/g.sum()),'rev %+.2f other %+.2f on %+.2f off %+.2f'%(g[rev].mean(),g[~rev].mean(),g[~rev&on].mean(),g[~rev&~on].mean()))
        gg=np.mean([G[m,s][0]-G[m,s][1] for s in(0,1,2)],0); print(m,'3-seed mean nine %.0f%% rev %+.2f other %+.2f'%(100*gg[k].sum()/gg.sum(),gg[rev].mean(),gg[~rev].mean()))
    # CognTKE seed 2
    d=np.load('work/dumps/cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz'); cq=d['test_query'].astype(int); cr=100/d['test_rank_ties_half']; print(cq[:3],q[:3])
    def key(q):
        q=q.copy(); q[:,3]=np.unique(q[:,3],return_inverse=True)[1]; return q
    def match(q,cq):
        cq=key(cq); 
        ko=lambda z:((z[:,3]*20000+z[:,0])*1000+z[:,1])*20000+z[:,2]
        a,bk=ko(q),ko(cq); so=np.argsort(bk); j=np.searchsorted(bk[so],a); j[j==len(so)]=0; assert (bk[so][j]==a).all(); return so[j]
    try:
        j=match(q,cq); cr=cr[j]
        for m in('logcl','retemp'):
            A=np.mean([G[m,s][0] for s in(0,1,2)],0); E=np.mean([G[m,s][1] for s in(0,1,2)],0); o=np.ones(len(A)); print(m,'3-seed minus CognTKE s2: with %+.2f'%(A-cr).mean(),ci(A-cr,o,q[:,3]),'without %+.2f'%(E-cr).mean(),ci(E-cr,o,q[:,3]))
    except Exception as ex: print('cogn',repr(ex))
    # means by set for ICEWS18
    N,b,c=nine('ICEWS18',256)
    for m in('logcl','retemp'):
        X=[(one(f'{m}_i18_released_seed{s}'),one(f'{m}_i18_strict_seed{s}')) for s in(0,1,2)]; q=X[0][0][0]; gg=np.mean([x[0][1]-x[1][1] for x in X],0); k=np.isin(q[:,1]%256,N); print(m,'i18 mean nine %.0f%%'%(100*gg[k].sum()/gg.sum()))
    # Re-Temp GDELT vs FreqDiff
    q,a=one('retemp_gdelt_released_seed0'); q2,e=one('retemp_gdelt_strict_seed0')
    for s in(1,2,3,2026):
        z=np.load(f'work/dumps/bestofk_audit__arrays__freqdiff_GDELT_seed{s}.npz'); fr=z['FR'][:1].astype(float); rr=z['RR'][:1]; print('FD GDELT',s,'FR',(100/fr).mean().round(2),'RR',rr[0][:4], 'n equal',(np.bincount(q[:,3])==z['n']).all()); f=(100/fr[0]); t=q[:,3]; n=np.bincount(t); F=np.bincount(t,f); 
        # step-level paired
        for nm,v in(('with',a),('without',e)): dd=np.bincount(t,v)-F; blk=np.arange(348)//24; I=np.random.default_rng(1).integers(0,15,(4000,15)); X=np.bincount(blk,dd)[I].sum(1)/np.bincount(blk,n)[I].sum(1); print('  ',nm,'%+.2f'%(dd.sum()/n.sum()),np.percentile(X,[2.5,97.5]).round(2))

if sys.argv[1]=="breadth":
    src=open('experiments/verification/recompute_15.py').read().split('def go(')[0]; exec(src)
    import sys
    for d in ('tkgl-polecat','tkgl-smallpedia'):
        h,X=load(d); n,NE,NR,T0,TR,V0=map(int,h); print(d,h)
        tr=X[X[:,0]<=TR]; c=np.bincount(tr[:,2],minlength=NR); M=np.zeros((NR,NR)) if NR<3000 else None
        K=lambda a,b,t:(t.astype(NN)*NE+a)*NE+b
        p=K(tr[:,1],tr[:,3],tr[:,0]); so=np.argsort(p,kind='stable'); sp=p[so]; q_=K(tr[:,3],tr[:,1],tr[:,0]); lo,hi=np.searchsorted(sp,q_),np.searchsorted(sp,q_,'right'); ln=hi-lo; has=(ln>0)
        ix=np.repeat(lo-np.r_[0,ln.cumsum()[:-1]],ln)+np.arange(ln.sum()); a=np.repeat(tr[:,2],ln).astype(NN); bb=tr[so[ix],2]; u,ct=np.unique(a*NR+bb,return_counts=True); best=np.zeros(NR); np.maximum.at(best,u//NR,ct/c[u//NR]); best[c<20]=0
        print('rows with any reverse %.1f%%'%(100*has.mean()),'top best-mirror rates',np.sort(best)[::-1][:6].round(3),'any-rev rate top',np.sort(np.where(c>=20,np.bincount(tr[:,2],has,NR)/np.maximum(c,1),0))[::-1][:6].round(2))
        day,w,wo=net(d); q=questions(X,NR,np.unique(day)); assert (q[:,0]==day).all(); g=w-wo; rev,on=strata(q,NE,NR)
        print('gain %+.2f'%g.mean(),ci(g,np.ones(len(g)),q,T0,1)); 
        B=best[q[:,2]%NR]
        for l,k in(('rev',rev),('on, not rev',on&~rev),('off list',~on),('best>=.3',B>=.3)): 
            if k.any(): print(' ',l,'%.1f%% gain %+.2f points %+.2f (%.0f%%)'%(100*k.mean(),g[k].mean(),g[k].sum()/len(g),100*g[k].sum()/g.sum()))
