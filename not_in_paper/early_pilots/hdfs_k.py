# Diagnostic landscape: allowed = witnessed nexts of the last-k suffix (back off to shorter if unseen); also variants
import json, numpy as np
from collections import Counter, defaultdict
D="work/data_seq/"
def load(f): return Counter(tuple(int(x) for x in l.split()) for l in open(D+f) if l.strip())
trc=load("hdfs_train"); tn,ta=load("hdfs_test_normal"),load("hdfs_test_abnormal")
def fit(seqs,K):
    T=[defaultdict(Counter) for _ in range(K+1)]
    for s,c in seqs.items():
        s=list(s)
        for t in range(1,len(s)):
            for k in range(1,K+1):
                if t>=k: T[k][tuple(s[t-k:t])][s[t]]+=c
    return T
def flag(T,s,k,minc=1):
    for t in range(1,len(s)):
        for kk in range(min(k,t),0,-1):
            c=T[kk].get(tuple(s[t-kk:t]))
            if c: ok={y for y,n in c.items() if n>=minc}; break
        else: ok=set()
        if s[t] not in ok: return True
    return False
T=fit(trc,10)
for k in range(1,11):
    fp=sum(c for s,c in tn.items() if flag(T,s,k)); tp=sum(c for s,c in ta.items() if flag(T,s,k))
    P=tp/max(tp+fp,1); R=tp/sum(ta.values()); print(k, "FP",fp,"TP",tp, "P %.3f R %.3f F1 %.3f"%(P,R,2*P*R/max(P+R,1e-9)),flush=True)
