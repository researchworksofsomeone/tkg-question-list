"""checks of the one50/del50 test (project files only, one core). usage: python3 -I r15.py GDELT 24"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
from collections import defaultdict
A='work/tgb2/aud/'; NN=np.int64; O=A
def load(d):
    h=np.fromfile(A+d+'.fbin',np.int32,6); return h,np.fromfile(A+d+'.fbin',np.int32,offset=24).reshape(-1,4)
def questions(X,NR,days):   # same order as feat.cpp + score()
    out=[]; 
    for d in days:
        a,b=np.searchsorted(X[:,0],[d,d+1]); x=X[a:b]
        for k in (0,1):
            y=np.c_[x[:,1],x[:,2],x[:,3]] if k==0 else np.c_[x[:,3],x[:,2]+NR,x[:,1]]
            y=y[np.lexsort((y[:,2],y[:,1],y[:,0]))]; out.append(np.c_[np.full(len(y),d),y])
    return np.concatenate(out)
def key(q,NE,NR): return ((q[:,0].astype(NN)*NE+q[:,1])*(2*NR)+q[:,2])*NE+q[:,3]
def strata(q,NE,NR):       # reverse asked same step same direction; answer among same-direction subjects
    inv=(q[:,2]>=NR).astype(NN); f=lambda a,b:((q[:,0].astype(NN)*2+inv)*NE+a)*NE+b
    P=np.unique(f(q[:,1],q[:,3])); rev=np.isin(f(q[:,3],q[:,1]),P); g=lambda a:(q[:,0].astype(NN)*2+inv)*NE+a; on=np.isin(g(q[:,3]),np.unique(g(q[:,1]))); return rev,on
def ci(num,den,q,T0,per,B=5000):
    t=np.unique((q[:,0]-T0)//per,return_inverse=True)[1]; n=t.max()+1; I=np.random.default_rng(1).integers(0,n,(B,n)); N=np.bincount(t,num,n)[I].sum(1); D=np.bincount(t,den.astype(float),n)[I].sum(1); return np.percentile(N/np.maximum(D,1e-9),[2.5,97.5]).round(2),n
def net(d,s=0):
    x,y=[np.load(O+f'net_{d}_{a}_{s}.npz') for a in('indep','strict')]; assert (x['day']==y['day']).all(); return x['day'],100*x['rr'].astype(float),100*y['rr'].astype(float)
def go(base,var,per):
    h,X=load(base); n,NE,NR,T0,TR,V0=map(int,h); h1,X1=load(var); print('headers',h,h1); h2,X2=load(base+'_del50')
    K=lambda Z:((Z[:,0].astype(NN)*NE+Z[:,1])*NR+Z[:,2])*NE+Z[:,3]
    print('subset of original:',np.isin(K(X1),K(X)).all(),np.isin(K(X2),K(X)).all(),'sorted',(np.diff(K(X1))>0).all())
    D1=np.fromfile(A+var+'.drop',np.int32).reshape(-1,4); D2=np.fromfile(A+base+'_del50.drop',np.int32).reshape(-1,4); print('kept+dropped=all',len(X1)+len(D1)==n,len(X2)+len(D2)==n)
    sp=lambda Z:np.where(Z[:,0]<=TR,0,np.where(Z[:,0]<T0,1,2)); print('rows by split',[(int((sp(X)==z).sum()),int((sp(D1)==z).sum()),int((sp(D2)==z).sum())) for z in range(3)])
    # mirror rate per relation from training rows, original
    def rates(Z):
        Z=Z[Z[:,0]<=TR]; kk=K(Z); kk.sort(); c=np.bincount(Z[:,2],minlength=NR); best=np.zeros(NR); TT=Z[:,0].astype(NN); pr=lambda a,b,t=TT:(t*NE+a)*NE+b; has=np.isin(pr(Z[:,3],Z[:,1]),np.unique(pr(Z[:,1],Z[:,3])))
        p1=pr(Z[:,1],Z[:,3]); so=np.argsort(p1,kind='stable'); sp1=p1[so]; H=np.flatnonzero(has); q_=pr(Z[H,3],Z[H,1],TT[H]); lo,hi_=np.searchsorted(sp1,q_),np.searchsorted(sp1,q_,'right'); ln=hi_-lo; ix=np.repeat(lo-np.r_[0,ln.cumsum()[:-1]],ln)+np.arange(ln.sum()); M=np.zeros((NR,NR)); np.add.at(M,(np.repeat(Z[H,2],ln),Z[so[ix],2]),1)
        best=np.where(c>=20,M.max(1)/np.maximum(c,1),0)
        return c,best,has.mean()
    c,b0,hh=rates(X); c1,b1,h1_=rates(X1); c2,b2,h2_=rates(X2); hi=b0>=.5
    print('relations >=.5:',{int(r):round(float(b0[r]),2) for r in np.flatnonzero(hi)}); print('same relations after one50',{int(r):round(float(b1[r]),2) for r in np.flatnonzero(hi)},'max rate after',b1.max().round(3)); print('after del50',{int(r):round(float(b2[r]),2) for r in np.flatnonzero(hi)}); print('train rows with any reverse: orig %.3f one50 %.3f del50 %.3f'%(hh,h1_,h2_))
    T=[]
    for nm,Z in((base,X),(var,X1),(base+'_del50',X2)):
        q=questions(Z,NR,np.unique(Z[Z[:,0]>=T0,0])); rev,on=strata(q,NE,NR); print(nm,'test questions',len(q),'hi-mirror %.1f%% reverse asked %.1f%% answer on list %.1f%%'%(100*hi[q[:,2]%NR].mean(),100*rev.mean(),100*on.mean()))
    out={}
    for nm,Z,s in((base,X,0),(var,X1,0),(base+'_del50',X2,0)):
        try: day,w,wo=net(nm,s)
        except Exception as ex: print(nm,s,'not there',repr(ex)[:80]); continue
        q=questions(Z,NR,np.unique(day)); assert len(q)==len(day) and (q[:,0]==day).all(); g=w-wo; rev,on=strata(q,NE,NR); one=np.ones(len(g)); out[nm,s]=(q,w,wo,g)
        print('\n==',nm,'seed',s,'without %.2f with %.2f gain %+.3f'%(wo.mean(),w.mean(),g.mean()),'block CI',*ci(g,one,q,T0,per),'step CI',*ci(g,one,q,T0,1))
        H=hi[q[:,2]%NR]
        for l,k in(('hi-mirror relations',H),('other relations',~H),('reverse asked',rev),('on list, reverse not asked',on&~rev),('answer not on list',~on)): print('   %-28s %5.1f%% with %.2f without %.2f gain %+.2f'%(l,100*k.mean(),w[k].mean(),wo[k].mean(),g[k].mean()),*ci(g*k,k,q,T0,per),'points %.2f'%(g[k].sum()/len(g)))
    if (base,0) in out:
        q0,w0,s0,g0=out[base,0]; k0=key(q0,NE,NR)
        for nm,Z in((var,X1),(base+'_del50',X2)):
            kq=key(questions(Z,NR,np.unique(q0[:,0])),NE,NR); m=np.isin(k0,kq); print('\nORIGINAL model scored only on questions kept in',nm,': n',m.sum(),'gain %.2f = %.0f%% of %.2f'%(g0[m].mean(),100*g0[m].mean()/g0.mean(),g0.mean()))
        for v2 in (var,base+'_del50'):
            if (v2,0) not in out: continue
            q1,w1,s1,g1=out[v2,0]; k1=key(q1,NE,NR); so=np.argsort(k0); j=np.searchsorted(k0[so],k1); j[j>=len(k0)]=0; ok=k0[so][j]==k1; i=so[j[ok]]; a,b=g0[i],g1[ok]; q=q1[ok]; H=hi[q[:,2]%NR]
            print(v2,'matched n',ok.sum(),'steps',len(np.unique(q[:,0])),'gain %.2f -> %.2f gone %.0f%%'%(a.mean(),b.mean(),100*(1-b.mean()/a.mean())),'change CI',*ci(b-a,np.ones(len(a)),q,T0,per))
            for l,k in(('hi',H),('other',~H)): print('   ',l,k.sum(),'gain %.2f -> %.2f'%(a[k].mean(),b[k].mean()),'released %.2f->%.2f strict %.2f->%.2f'%(w0[i][k].mean(),w1[ok][k].mean(),s0[i][k].mean(),s1[ok][k].mean()))
import sys
go(sys.argv[1],sys.argv[1]+'_one50',int(sys.argv[2]))
