import numpy as np,glob,re,os,json
L="results/list_controls/"
def load(m,ds,arm,s):
    f=(L+f"refix/logcl_{ds}_{arm}_seed{s}.npz") if m=="logcl" else L+f"listcontrols_retemp__arrays__retemp_{ds}_{arm}_seed{s}.npz"
    return np.load(f) if os.path.exists(f) else None
def boot(t,v,mask):
    d=np.unique(t,return_inverse=True)[1]; n=d.max()+1
    a=np.bincount(d,v*mask,minlength=n); c=np.bincount(d,mask.astype(float),minlength=n)
    I=np.random.default_rng(0).integers(0,n,(3000,n)); b=a[I].sum(1)/c[I].sum(1)
    return a.sum()/c.sum(),*np.percentile(b,[2.5,97.5])
out=[]
for m,ds,nr in [("logcl","orig",230),("logcl","i18",256),("logcl","one18",256),("retemp","orig",230),("retemp","i18",256),("retemp","i0515",251),("retemp","gdelt",240),("retemp","one18",256)]:
    G=[];H=[];S=[]
    for s in range(3):
        a,b=load(m,ds,"released",s),load(m,ds,"strict",s)
        if a is None or b is None: continue
        qk,rk=("question","ours") if m=="logcl" else ("test_question","test_rank")
        q=a[qk]; assert (q==b[qk]).all()
        A,B=100/a[rk].astype(float),100/b[rk].astype(float)
        G.append(A);H.append(B);S.append(s)
        if m=="logcl":
            f=L+f"listcontrols_logcl__arrays__logcl_{ds}_released_seed{s}.npz"; a=np.load(f) if os.path.exists(f) else a
        if "test_strict_scoring_rank" in a.files and (a["test_strict_scoring_question"]==q).all(): inf=100/a["test_strict_scoring_rank"].astype(float)
        else: inf=None
        if inf is not None: out.append((m,ds,s,"inference-only: released %.2f, same weights one question %.2f"%(A.mean(),inf.mean())))
    if not G: print(m,ds,"no arrays");continue
    A,B=np.mean(G,0),np.mean(H,0); inv=(q[:,1]>=nr); 
    R=q[:,1].max()//2+1; assert R<=nr and (inv.sum()*2==len(q)),(R,nr,inv.mean())
    key=q[:,3]*2+inv; N=10**6
    subj={}; 
    for (x,r,o,t),k in zip(q.tolist(),key.tolist()): subj.setdefault((k,x),0); subj[(k,x)]+=1
    cov=np.array([((k,o) in subj) and not(o==x and subj[(k,o)]==1) for (x,r,o,t),k in zip(q.tolist(),key.tolist())])
    rows={ (x,o,k) for (x,r,o,t),k in zip(q.tolist(),key.tolist())}
    rev=np.array([(o,x,k) in rows for (x,r,o,t),k in zip(q.tolist(),key.tolist())])
    print(f"\n{m} {ds} seeds {S} n={len(q)} days={len(np.unique(q[:,3]))}")
    for nm,k in [("all",np.ones(len(q),bool)),("forward",~inv),("inverse",inv),("covered",cov),("  covered, reverse pair asked",cov&rev),("  covered, no reverse pair",cov&~rev),("uncovered",~cov)]:
        g=boot(q[:,3],A-B,k); print(f"  {nm:30s} {100*k.mean():5.1f}%  with {A[k].mean():6.2f} without {B[k].mean():6.2f} gain {g[0]:+.2f} [{g[1]:.2f}, {g[2]:.2f}]  share {100*(A-B)[k].sum()/(A-B).sum():.0f}%")
print()
for x in out: print(*x)
