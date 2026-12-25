import sys,re,numpy as np,os,time
from collections import defaultdict
src=open('work/lst/nbc.py').read(); i=src.index('def extend_filter('); 
body=src[i:]; body=body[:body.index('\ndef run_cogn')]
exec(body)
class D: pass
def load(p):
    d=D(); d.num_relation=230; d.time2id={}; d.time_filter={}; d.q={}
    for n in ('train','valid','test'):
        for l in open(p+f'/{n}.txt'):
            a=l.split(); s,r,o,t=int(a[0]),int(a[1]),int(a[2]),a[3]
            if t not in d.time2id: d.time2id[t]=len(d.time2id); d.time_filter[d.time2id[t]]=defaultdict(list)
            for x in ((s,r,o),(o,r+230,s)):
                d.time_filter[d.time2id[t]][x[:2]].append(x[2]); d.q.setdefault((n,t),[]).append(x)
    return d
b='work/lst/K/w/CognTKE/data/'; o=load(b+'ICEWS14'); c=load(b+'ICEWS14_one'); extend_filter(c,b+'ICEWS14_one',print)
bad=n=0
for (sp,t),qs in c.q.items():
    if sp=='train': continue
    for s,r,x in qs:
        n+=1; bad+= set(c.time_filter[c.time2id[t]][(s,r)])!=set(o.time_filter[o.time2id[t]][(s,r)])
print('questions',n,'with a filter different from the original',bad)
k=0
for (sp,t),qs in c.q.items():
    if sp=='train': continue
    for s,r,x in qs:
        A=set(c.time_filter[c.time2id[t]][(s,r)]); B=set(o.time_filter[o.time2id[t]][(s,r)])
        if A!=B and k<8: k+=1; print(sp,t,(s,r%230,r>=230,x),'extra',sorted(A-B)[:5],'missing',sorted(B-A)[:5])
