import numpy as np
B="work/nng/work/data/raw/data/"
for ds in ("ICEWS14s","ICEWS18","ICEWS05-15"):
    X={n:np.loadtxt(B+ds+f"/{n}.txt",dtype=np.int64)[:,:4] for n in ("train","test")}; t=np.unique(X["train"],axis=0)
    nm=[l.split("\t")[0].strip() for l in open(B+ds+"/relation2id.txt",encoding="utf-8")]
    P={}
    for s,r,o,d in t.tolist(): P.setdefault((s,o,d),set()).add(r)
    R={r:t[t[:,1]==r] for r in np.unique(t[:,1])}; te=np.bincount(X["test"][:,1],minlength=len(nm)); res=[]
    for r,f in R.items():
        c={}
        for s,_,o,d in f.tolist():
            for x in P.get((o,s,d),()): c[x]=c.get(x,0)+1
        if c:
            b=max(c,key=c.get); res.append((c[b]/len(f),len(f),nm[r],nm[b],te[r]))
    res.sort(reverse=True)
    for k in (20,50,100): print(ds,"support >=",k,"rate>=.90:",sum(a>=.9 for a,n,*_ in res if n>=k),"next highest %.4f"%max(a for a,n,*_ in res if n>=k and a<.9))
    for x in res:
        if x[0]>=.9 and x[1]>=20: print("   %.3f n=%d %s <- %s | test rows %d"%x)
