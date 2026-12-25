# usage: dedup2.py DATASET -> writes DATASET+"_one" (one copy per event) and "_del" (placebo: same number of rows deleted among facts with no same-day reverse)
import numpy as np, os, sys
B="work/nng/work/data/raw/data/"; ds=sys.argv[1]; D=B+ds+"/"
names=[l.rstrip('\n').split('\t')[0].replace(' ','_') for l in open(D+'relation2id.txt')]; ix=names.index
sym=[ix(n) for n in("Consult","Engage_in_negotiation","Sign_formal_agreement","Discuss_by_telephone","Meet_at_a_'third'_location")]
swap={ix('Host_a_visit'):ix('Make_a_visit'),ix('Receive_deployment_of_peacekeepers'):ix('Provide_military_protection_or_peacekeeping')}
R={n:np.unique(np.loadtxt(D+n+".txt",dtype=np.int64)[:,:4],axis=0) for n in("train","valid","test")}
for tag in("_one","_del"): os.makedirs(B+ds+tag,exist_ok=True); open(B+ds+tag+'/stat.txt','w').write(open(D+'stat.txt').read())
r1,r2=np.random.default_rng(163),np.random.default_rng(164)
w=lambda tag,n,b:np.savetxt(B+ds+tag+"/"+n+".txt",b[np.lexsort((b[:,2],b[:,1],b[:,0],b[:,3]))],fmt='%d',delimiter='\t')
for n,a in R.items():
    b=a.copy()
    for h,m in swap.items(): x=b[:,1]==h; b[x]=np.c_[b[x,2],np.full(x.sum(),m),b[x,0],b[x,3]]
    b=np.unique(b,axis=0); y=np.isin(b[:,1],sym); c=b[y]; c=np.unique(np.c_[np.minimum(c[:,0],c[:,2]),c[:,1],np.maximum(c[:,0],c[:,2]),c[:,3]],axis=0)
    f=r1.random(len(c))<.5; c[f]=c[f][:,[2,1,0,3]]; b=np.concatenate([b[~y],c]); w("_one",n,b); k=len(a)-len(b)
    P={(t,s,o) for s,r,o,t in a.tolist()}; free=np.flatnonzero([(t,o,s) not in P for s,r,o,t in a.tolist()]); d=r2.choice(free,min(k,len(free)),replace=False)
    w("_del",n,np.delete(a,d,0)); print(ds,n,len(a),'one-copy',len(b),'placebo',len(a)-len(d),'days kept',len(np.unique(a[:,3]))==len(np.unique(b[:,3])))
