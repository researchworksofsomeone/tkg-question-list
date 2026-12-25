"""Independent checks. (a) matched-question list gain, own code; (b) own untrained rule (rank by explicit lexicographic tuple, no big float weights);
(c) mirror support; (d) hosts per day; (e) small arithmetic. One core."""
import sys, glob, json, numpy as np
from collections import defaultdict, Counter
L="work/lcl/"; B="work/nng/work/data/raw/data/"
part=sys.argv[1]
def one(p):
    f=sorted(glob.glob(L+"live*/"+p)); print("   file",f); return f[0]
if part=="a":
    NINE={1,4,5,12,17,19,27,114}
    def ld(p):
        z=np.load(one(p)); q=z["test_question"].astype(int); r=z["test_rank"].astype(float); return q,r
    runs={"LogCL s0":["logcl_question_list_seed0__arrays__logcl_released_seed0.npz","logcl_question_list_seed0__arrays__logcl_strict_seed0.npz","logcl_part2b__arrays__logcl_one_released_seed0.npz","logcl_part2b__arrays__logcl_one_strict_seed0.npz"],
     "ReTemp s0":["listmodels__arrays__retemp_orig_released_seed0.npz","listmodels__arrays__retemp_orig_strict_seed0.npz","listmodels__arrays__retemp_one_released_seed0.npz","listmodels__arrays__retemp_one_strict_seed0.npz"],
     "ReTemp s1":["listmodels*__arrays__retemp_orig_released_seed1.npz","listmodels*__arrays__retemp_orig_strict_seed1.npz","listmodels3__arrays__retemp_one_released_seed1.npz","listmodels3__arrays__retemp_one_strict_seed1.npz"]}
    for m,fs in runs.items():
        D=[]; own=[]
        for p in fs:
            q,r=ld(p); d0=q[:,3].min(); days=sorted(set(q[:,3])); ix={d:i for i,d in enumerate(days)}
            dd=defaultdict(list)
            for (s,rr,o,t),x in zip(q.tolist(),r): dd[(s,rr,o,ix[t])].append(100/x)
            own.append((100/r).mean()); D.append({k:np.mean(v) for k,v in dd.items()}); print("   rows",len(q),"unique",len(dd),"days",len(days),"MRR own set %.3f"%own[-1])
        K=set(D[0]); 
        for d in D[1:]: K&=set(d)
        K=sorted(K); X=np.array([[d[k] for d in D] for k in K]); day=np.array([k[3] for k in K]); nine=np.array([k[1]%230 in NINE for k in K])
        def st(M): g=M[...,0]-M[...,1]; h=M[...,2]-M[...,3]; return g,h,g-h,100*(1-h/g)
        rng=np.random.default_rng(7)
        for nm,sel in(("all",np.ones(len(K),bool)),("nine",nine),("other",~nine)):
            S=np.zeros((31,4)); C=np.zeros(31); np.add.at(S,day[sel],X[sel]); np.add.at(C,day[sel],1)
            W=rng.multinomial(31,np.ones(31)/31,size=10000); M=(W@S)/(W@C)[:,None]
            print(m,nm,sel.sum(),"gain orig %.2f one %.2f diff %.2f gone %.1f%%"%st(X[sel].mean(0)),"CI",[np.round(np.percentile(v,[2.5,97.5]),2).tolist() for v in st(M)])
        g=own[0]-own[1];h=own[2]-own[3]; print("  own test sets: %.3f -> %.3f gone %.2f%%"%(g,h,100*(1-h/g)))
        # question-mix only: gain of ORIGINAL models all vs matched
if part=="b":
    for ds in sys.argv[2:]:
        rd=lambda n:[tuple(map(int,l.split()[:4])) for l in open(B+ds+f"/{n}.txt")]
        tr,va,te=rd("train"),rd("valid"),rd("test"); NE,NR=map(int,open(B+ds+"/stat.txt").read().split()[:2])
        trs=set(tr); by=Counter(r for s,r,o,t in trs); pair=defaultdict(set)
        for s,r,o,t in trs: pair[(s,o,t)].add(r)
        hh=Counter()
        for s,r,o,t in trs:
            for x in pair.get((o,s,t),()): hh[(r,x)]+=1
        mir={r:x for (r,x),h in hh.items() if by[r]>=20 and h>=.9*by[r]}; print(ds,"mirror map",mir)
        day=defaultdict(list)
        for f in tr+va+te: day[f[3]].append(f)
        Tt=set(f[3] for f in te); last3=[defaultdict(dict),defaultdict(dict)]; last2=[defaultdict(dict),defaultdict(dict)]; anyd=defaultdict(dict); pop=[defaultdict(Counter),defaultdict(Counter)]
        allq=[];res=[];daylab=[]; hosts=[]; cov=[]
        for t in sorted(day):
            F=day[t]; U=set(F)
            if t in Tt:
                for k in (0,1):
                    Q=[(s,r,o) if k==0 else (o,r,s) for s,r,o,_ in F]        # duplicates kept
                    asked=defaultdict(set); true=defaultdict(set)
                    for s,r,o in Q: asked[r].add(s); true[(s,r)].add(o)
                    cache={}
                    for s,r,o in Q:
                        if (s,r) not in cache:
                            a=np.zeros(NE);b=np.zeros(NE);b2=np.zeros(NE);c=np.zeros(NE);l=np.zeros(NE)
                            for x,v in last3[k][(s,r)].items(): a[x]=v
                            for x,v in last2[k][s].items(): b[x]=v
                            for x,v in anyd[s].items(): b2[x]=v
                            for x,v in pop[k][r].items(): c[x]=v
                            if r in mir:
                                l[list(asked[mir[r]])]=1
                            cache[(s,r)]=(a,b,b2,c,l)
                        a,b,b2,c,l=cache[(s,r)]; ok=np.ones(NE,bool); ok[list(true[(s,r)]-{o})]=False
                        def rk(keys):
                            gt=np.zeros(NE,bool); eq=np.ones(NE,bool)
                            for z in keys: gt|=eq&(z>z[o]); eq&=(z==z[o])
                            return 1+(gt&ok).sum()+.5*((eq&ok).sum()-1)
                        nos=l.copy(); nos[s]=0
                        res.append([1/rk((a,b,c)),1/rk((l,a,b,c)),1/rk((a,b2,c)),1/rk((l,a,b2,c)),1/rk((nos,a,b,c))]); daylab.append(t); allq.append((s,r+k*NR,o,t)); 
                        if k==0 and r in mir: cov.append(l[o])
            for s,r,o,_ in U:
                last3[0][(s,r)][o]=t; last3[1][(o,r)][s]=t; last2[0][s][o]=t; last2[1][o][s]=t; anyd[s][o]=t; anyd[o][s]=t; pop[0][r][o]+=1; pop[1][r][s]+=1
        R=100*np.array(res); np.savez("work/lab3/tmp13/rule_"+ds+".npz",R=R,Q=np.array(allq)); print(ds,"n",len(R),"MRR [history, day list, history w/ contact either direction, +list, list without own subject]",R.mean(0).round(2),"covered fwd %.2f"%(100*np.mean(cov)),flush=True)
if part=="c":
    for ds in("ICEWS14s","ICEWS18","ICEWS05-15"):
        tr=set(tuple(map(int,l.split()[:4])) for l in open(B+ds+"/train.txt")); te=[tuple(map(int,l.split()[:4])) for l in open(B+ds+"/test.txt")]
        nm=[l.split("\t")[0] for l in open(B+ds+"/relation2id.txt",encoding="utf-8")]
        by=Counter(f[1] for f in tr); P=defaultdict(set)
        for s,r,o,t in tr: P[(s,o,t)].add(r)
        h=Counter()
        for s,r,o,t in tr:
            for x in P.get((o,s,t),()): h[(r,x)]+=1
        best=defaultdict(float)
        for (r,x),v in h.items(): best[r]=max(best[r],v/by[r])
        for k in(1,20,50,100): print(ds,k,sum(v>=.9 for r,v in best.items() if by[r]>=k),"next %.3f"%max(v for r,v in best.items() if by[r]>=k and v<.9))
        print("  sizes",{nm[r]:by[r] for r,v in best.items() if v>=.9 and by[r]>=20},"test rows",len(te),"unique",len(set(te)))
        c=Counter(f[1] for f in te); print("  test counts of low-support mirrored",{nm[r]:c[r] for r,v in best.items() if v>=.9 and by[r]<50})
        if ds=="ICEWS14s":
            H=nm.index("Host_a_visit"); M=nm.index("Make_a_visit"); d=defaultdict(set)
            for s,r,o,t in te:
                if r==H: d[t].add(s)
            z=[len(v) for v in d.values()]; print("  hosts per day",len(z),np.median(z),min(z),max(z)); w=[len(d[t]) for s,r,o,t in te if r==M]; print("  per event median",np.median(w))
if part=="d":   # paired day-block intervals on ICEWS14: rule minus reruns, strict and released list models (after part b)
    z=np.load("work/lab3/tmp13/rule_ICEWS14s.npz"); Q=z["Q"]; ix={d:i for i,d in enumerate(sorted(set(Q[:,3])))}
    rule={(a,b,c,ix[d]):v for (a,b,c,d),v in zip(Q.tolist(),z["R"])}
    F={"CognTKE s2":("work/dumps/cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz","test_query","test_rank_ties_half")}
    F.update({f"{m} {a}":(sorted(glob.glob(L+"live*/"+p%a))[0],"test_question","test_rank") for m,p in (("LogCL s0","logcl_question_list_seed0__arrays__logcl_%s_seed0.npz"),("Re-Temp s0","listmodels__arrays__retemp_orig_%s_seed0.npz")) for a in("released","strict")})
    for n,(f,qk,rk_) in F.items():
        y=np.load(f); q=y[qk].astype(int); r=y[rk_].astype(float); jx={d:i for i,d in enumerate(sorted(set(q[:,3])))}
        D=[(jx[d],100/x,*rule[(a,b,c,jx[d])][:2]) for (a,b,c,d),x in zip(q.tolist(),r)]; D=np.array(D); day=D[:,0].astype(int)
        C=np.bincount(day,minlength=31); W=np.random.default_rng(3).multinomial(31,np.ones(31)/31,size=10000)
        for nm,e in(("history rule",D[:,2]-D[:,1]),("list rule",D[:,3]-D[:,1])):
            b=(W@np.bincount(day,e,31))/(W@C); print(f"{nm} minus {n} ({D[:,1].mean():.2f}): {e.mean():+.2f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}]")
