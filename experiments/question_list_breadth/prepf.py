import sys, numpy as np, pandas as pd, os
B="work/nng/work/data/raw/data/"; T="work/tgb2/"
def write(name,tr,va,te,NE,NR):
    A=np.concatenate([tr,va,te]); n=len(A); u=np.unique(A[:,[3,0,1,2]],axis=0).astype(np.int32); days=np.unique(u[:,0]); u[:,0]=np.searchsorted(days,u[:,0])
    T0=np.searchsorted(days,te[:,3].min()); TR=np.searchsorted(days,tr[:,3].max())
    with open(name+".fbin","wb") as f: np.array([len(u),NE,NR,T0,TR,np.searchsorted(days,va[:,3].min())],np.int32).tofile(f); u.tofile(f)
    print(name,"rows",n,"unique",len(u),"entities",NE,"relations",NR,"steps",len(days),"test steps",len(days)-T0,"test rows",len(te),flush=True)
for ds in sys.argv[1:]:
    if ds.startswith("tkgl"):
        x=pd.read_csv({"tkgl-polecat":T+"polecat/tkgl-polecat_edgelist.csv","tkgl-icews":T+"icews/tkgl-icews_edgelist.csv","tkgl-smallpedia":"work/tgbs/tkgl-smallpedia_edgelist.csv","tkgl-wikidata":T+"wikidata.csv"}[ds])
        t=x.iloc[:,0].to_numpy(); e=pd.factorize(np.concatenate([x["head"].to_numpy(),x["tail"].to_numpy()]))[0]; r=pd.factorize(x["relation_type"])[0]; n=len(x)
        if ds=="tkgl-icews" or ds=="tkgl-polecat": r=x["relation_type"].to_numpy(); 
        A=np.c_[e[:n],r,e[n:],t].astype(np.int64); a,b=np.quantile(t,[.70,.85]); write(ds,A[t<=a],A[(t>a)&(t<=b)],A[t>b],int(e.max())+1,int(r.max())+1)
    else:
        X=[np.loadtxt(B+ds+f"/{n}.txt",dtype=np.int64)[:,:4] for n in("train","valid","test")]; NE,NR=map(int,open(B+ds+"/stat.txt").read().split()[:2]); write(ds,*X,NE,NR)
