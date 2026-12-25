import numpy as np, json
from collections import defaultdict, Counter
L='work/lcl/'; B='work/nng/work/data/raw/data/'; G='work/fs/g/'; D='work/dumps/'
rng=np.random.default_rng(99)
NINE=("Consult","Engage_in_negotiation","Sign_formal_agreement","Discuss_by_telephone","Meet_at_a_'third'_location","Host_a_visit","Make_a_visit","Receive_deployment_of_peacekeepers","Provide_military_protection_or_peacekeeping")
DS={'14':'ICEWS14s','18':'ICEWS18','05':'ICEWS05-15'}
def names(ds): return [l.rstrip('\n').split('\t')[0].replace(' ','_') for l in open(B+ds+'/relation2id.txt',encoding='utf-8')]
N={k:names(v) for k,v in DS.items()}; S9={k:[N[k].index(x) for x in NINE] for k in N}
def fix(q): q=q.astype(int).copy(); q[:,3]=np.unique(q[:,3],return_inverse=True)[1]; return q
def ld(f,k=None):
    z=np.load(f if f[0]=='/' else L+f); c='test_query' in z.files
    q=fix(z['test_query' if c else 'test_question']); r=z[k or ('test_rank_ties_half' if c else 'test_rank')].astype(float); o=np.lexsort(q.T[::-1]); return q[o],100/r[o]
def ci(d,t,m=None,R=5000):
    m=np.ones(len(d),bool) if m is None else m; n=t.max()+1; I=rng.integers(0,n,(R,n)); s,w=np.bincount(t[m],d[m],n),np.bincount(t[m],minlength=n)
    return '%+.2f [%.2f, %.2f]'%(d[m].mean(),*np.percentile(s[I].sum(1)/w[I].sum(1),[2.5,97.5]))
M='liveM/listmodels2__arrays__%s_seed0.npz'; X3='liveN/listmodels3__arrays__%s.npz'
P={'LogCL i18':('18',X3%'logcl_i18_released_seed0',X3%'logcl_i18_strict_seed0'),'ReTemp i18':('18',M%'retemp_i18_released',M%'retemp_i18_strict'),
'ReTemp 05-15':('05',M%'retemp_i0515_released',M%'retemp_i0515_strict'),'DiMNet i18':('18',M%'dimnet_i18_released',M%'dimnet_i18_strict'),
'DiMNet 14 s1':('14',X3%'dimnet_orig_released_seed1',X3%'dimnet_orig_strict_seed1'),'DiMNet one s0':('14',X3%'dimnet_one_released_seed0',X3%'dimnet_one_strict_seed0'),
'ReTemp one s1':('14',X3%'retemp_one_released_seed1',X3%'retemp_one_strict_seed1')}
X={}
print('=== A recompute')
for k,(d0,a,b) in P.items():
    (q,x),(p,y)=ld(a),ld(b); assert (q==p).all(); nr=len(N[d0]); m=np.isin(q[:,1]%nr,S9[d0]); d=x-y; X[k]=(d0,q,x,y,m)
    print('%-14s n %d days %d %.2f/%.2f'%(k,len(q),q[:,3].max()+1,x.mean(),y.mean()),ci(d,q[:,3]),'| nine %.2f/%.2f'%(x[m].mean(),y[m].mean()),ci(d,q[:,3],m),'| oth %.2f/%.2f'%(x[~m].mean(),y[~m].mean()),ci(d,q[:,3],~m),'| qs %.1f%% share %.0f%%'%(100*m.mean(),100*d[m].sum()/d.sum()))
def allq(ds):
    a=np.loadtxt(B+ds+'/test.txt',dtype=np.int64)[:,:4]; nr=int(open(B+ds+'/stat.txt').read().split()[1]); c=a[:,[2,1,0,3]].copy(); c[:,1]+=nr; Q=np.concatenate([a,c]); return Q[np.argsort(Q[:,3],kind='stable')]
print('=== WIKI / YAGO')
for ds in ('WIKI','YAGO'):
    Q=fix(allq(ds)); s,i=[100*np.load(G+f'{ds}_{a}_0.json.test_rr.npy') for a in ('strict','indep')]; d=i-s; n=Q[:,3].max()+1
    py=np.array([d[Q[:,3]==t].mean() for t in range(n)]); print(ds,'n',len(Q),'time steps',n,'%.2f/%.2f'%(s.mean(),i.mean()),ci(d,Q[:,3]),'t-based by step %+.2f +- %.2f(se)'%(py.mean(),py.std(ddof=1)/n**.5),'per step',np.round(py,2))
print('=== B selection of the nine: rule from TRAIN rows only')
AUTO={}
for k,ds in DS.items():
    a=np.unique(np.loadtxt(B+ds+'/train.txt',dtype=np.int64)[:,:4],axis=0); nr=len(N[k]); by=defaultdict(set)
    for s,r,o,t in a.tolist(): by[s,o,t].add(r)
    n=np.bincount(a[:,1],minlength=nr); mir=Counter()
    for s,r,o,t in a.tolist():
        for r2 in by.get((o,s,t),()): mir[r,r2]+=1
    best={r:max(((mir[r,r2]/n[r],r2) for r2 in range(nr) if (r,r2) in mir),default=(0,-1)) for r in range(nr) if n[r]>=20}
    top=sorted(best.items(),key=lambda x:-x[1][0])[:14]; AUTO[k]=(best,n)
    print(k,'top mirrored rate:',[(N[k][r][:28],round(v,2),N[k][p][:14],int(n[r]),'*' if r in S9[k] else '') for r,(v,p) in top])
    print('   rate>=0.5 set equals the nine:',set(r for r,(v,_) in best.items() if v>=.5)==set(S9[k]),'| not in nine but >=.5:',[N[k][r] for r,(v,_) in best.items() if v>=.5 and r not in S9[k]])
print('=== gain by mirrored rate (train) of the relation; and placebo relation sets')
for k in ('LogCL i18','ReTemp i18','ReTemp 05-15','DiMNet i18'):
    d0,q,x,y,m=X[k]; nr=len(N[d0]); best,_=AUTO[d0]; rt=np.array([best.get(r,(0,0))[0] for r in range(nr)])[q[:,1]%nr]; d=x-y
    print(k,[(f'{lo}-{hi}',int(((rt>=lo)&(rt<hi)).sum()),round(d[(rt>=lo)&(rt<hi)].mean(),2)) for lo,hi in ((0,.02),(.02,.05),(.05,.1),(.1,.2),(.2,.5),(.5,1.01)) if ((rt>=lo)&(rt<hi)).any()])
    T=(d0,); w=np.bincount(q[~m,1]%nr,minlength=nr); g=np.bincount(q[~m,1]%nr,d[~m],nr); rs=[r for r in range(nr) if w[r]]; best_sh=0; tgt=m.sum(); sh=[]
    for _ in range(3000):
        rng.shuffle(rs); c=0; h=0
        for r in rs:
            if c+w[r]<=tgt*1.05: c+=w[r]; h+=g[r]
            if c>=tgt*.95: break
        sh.append(100*h/d.sum())
    print('   placebo sets of other relations with the same question count: share of gain median %.0f%%, max %.0f%%'%(np.median(sh),max(sh)))
    o=np.argsort(-(g/np.maximum(w,1))*(w>=50)); print('   top other relations by gain (n>=50):',[(N[d0][r][:30],int(w[r]),round(g[r]/w[r],1)) for r in o[:6]])
print('=== C direct route: is (answer, own direction, same or partner relation) in the list?')
PA={'Host_a_visit':'Make_a_visit','Make_a_visit':'Host_a_visit','Receive_deployment_of_peacekeepers':'Provide_military_protection_or_peacekeeping','Provide_military_protection_or_peacekeeping':'Receive_deployment_of_peacekeepers'}
for k in ('LogCL i18','ReTemp i18','ReTemp 05-15'):
    d0,q,x,y,m=X[k]; nr=len(N[d0]); pr=np.arange(nr)
    for a,b in PA.items(): pr[N[d0].index(a)]=N[d0].index(b)
    H={tuple(v) for v in q.tolist()}; mir=np.array([(o,pr[r%nr]+(nr if r>=nr else 0),s,t) in H for s,r,o,t in q.tolist()])
    A={(s,r>=nr,t):0 for s,r,o,t in q.tolist()}; sub=np.array([(o,r>=nr,t) in A for s,r,o,t in q.tolist()])
    anyrev={(s,o,t,r>=nr) for s,r,o,t in q.tolist()}; rev=np.array([(o,s,t,r>=nr) in anyrev for s,r,o,t in q.tolist()]); d=x-y; tt=q[:,3]
    for n,g in (('nine, mirror present',m&mir),('nine, mirror absent',m&~mir),('oth, reverse fact today',~m&rev),('oth, answer asked today, no reverse',~m&~rev&sub),('oth, answer not asked',~m&~sub)): print('%-13s %-36s n %5d rel %.1f str %.1f'%(k,n,g.sum(),x[g].mean(),y[g].mean()),ci(d,tt,g),'share %.0f%%'%(100*d[g].sum()/d.sum()))
print('=== D is strict crippled? against list-free models on identical questions')
def small(ds,a,s): Q=fix(allq(ds)); o=np.lexsort(Q.T[::-1]); return Q[o],100*np.load(G+f'{ds}_{a}_{s}.json.test_rr.npy')[o]
for k,ds in (('LogCL i18','ICEWS18'),('ReTemp i18','ICEWS18'),('ReTemp 05-15','ICEWS05-15')):
    d0,q,x,y,m=X[k]
    for s in (0,1):
        Q,z=small(ds,'strict',s); assert (Q==q).all(); print(k,'small strict s%d %.2f nine %.2f oth %.2f'%(s,z.mean(),z[m].mean(),z[~m].mean()),'| strict-small',ci(y-z,q[:,3]),'nine',ci(y-z,q[:,3],m),'oth',ci(y-z,q[:,3],~m))
print('=== E order on a second set, no retraining')
def kept(d0,q):
    Q=fix(allq(DS[d0]+'_one')); nr=len(N[d0]); H={tuple(v) for v in Q.tolist()}; pr=np.arange(nr)
    for a,b in PA.items(): pr[N[d0].index(a)]=N[d0].index(b)
    f=np.array([tuple(v) in H for v in q.tolist()]); print('  kept',f.sum(),'of one-copy',len(Q)); return f
q=X['ReTemp 05-15'][1]; C,z=ld(D+'cogntke_0515_seed0__arrays__cogntke_ICEWS05-15_seed0_best.npz'); assert (C==q).all(); m=X['ReTemp 05-15'][4]; f=kept('05',q)
for w,v in (('released',X['ReTemp 05-15'][2]),('strict',X['ReTemp 05-15'][3])): d=v-z; print('ReTemp05',w,'%.2f - CognTKE s0 %.2f'%(v.mean(),z.mean()),ci(d,q[:,3]),'nine',ci(d,q[:,3],m),'oth',ci(d,q[:,3],~m),'kept qs',ci(d,q[:,3],f))
q=X['LogCL i18'][1]; m=X['LogCL i18'][4]; f=kept('18',q)
# order of the FreqDiff rows: from the closure pickle if present, else try the stable orders
a=np.loadtxt(B+'ICEWS18/test.txt',dtype=np.int64)[:,:4]; c=a[:,[2,1,0,3]].copy(); c[:,1]+=len(N['18'])
V={}
ts=np.unique(a[:,3]); byday=np.concatenate([np.concatenate([a[a[:,3]==t],c[c[:,3]==t]]) for t in ts]); 
for nm in ('freqdiff','nadex'):
  for s in (1,2,3): V[nm,s]=100/np.load(D+f'bestofk_audit__arrays__{nm}_ICEWS18_seed{s}.npz')['FR'][0].astype(float)
O=fix(byday); o=np.lexsort(O.T[::-1]); assert (O[o]==q).all(); ref=small('ICEWS18','strict',0)[1]
for key,v in V.items(): print(key,'mean %.2f corr with small strict %.3f (alignment check)'%(v.mean(),np.corrcoef(v[o],ref)[0,1]))
for k in ('LogCL i18','ReTemp i18'):
    for s in (1,2,3):
        z=V['freqdiff',s][o]
        for w,v in (('released',X[k][2]),('strict',X[k][3])): d=v-z; print(k,w,'- FreqDiff s%d %.2f'%(s,z.mean()),ci(d,q[:,3]),'nine',ci(d,q[:,3],m),'oth',ci(d,q[:,3],~m),'kept',ci(d,q[:,3],f))
print('=== F both settings: small network against the released models, list against list')
Z='liveL/listmodels__arrays__retemp_orig_%s_seed0.npz'; (q,x),(p,y)=ld(Z%'released'),ld(Z%'strict'); X['ReTemp 14']=('14',q,x,y,np.isin(q[:,1]%len(N['14']),S9['14']))
Z='live/logcl_question_list_seed0__arrays__logcl_%s_seed0.npz'; (q,x),(p,y)=ld(Z%'released'),ld(Z%'strict'); X['LogCL 14']=('14',q,x,y,np.isin(q[:,1]%len(N['14']),S9['14']))
for k in ('LogCL 14','ReTemp 14','LogCL i18','ReTemp i18','ReTemp 05-15'):
    d0,q,x,y,m=X[k]; a=small(DS[d0],'strict',0); b=small(DS[d0],'indep',0); assert (a[0]==q).all()
    print('%-13s model %.2f/%.2f small %.2f/%.2f (list/no list)'%(k,x.mean(),y.mean(),b[1].mean(),a[1].mean()),'| list: model-small',ci(x-b[1],q[:,3]),'| none: model-small',ci(y-a[1],q[:,3]),'| cross: model with list - small without',ci(x-a[1],q[:,3]))
print('=== G all relations with train mirrored rate>=.5: share of gain; same-direction reverse fact: share of gain and of questions')
for k in X:
    d0,q,x,y,m=X[k]
    if 'one' in k: continue
    nr=len(N[d0]); best,_=AUTO[d0]; w=np.array([best.get(r,(0,0))[0] for r in range(nr)])[q[:,1]%nr]>=.5; d=x-y; H={(s,o,t,r>=nr) for s,r,o,t in q.tolist()}; rev=np.array([(o,s,t,r>=nr) in H for s,r,o,t in q.tolist()])
    print('%-13s >=.5: qs %.0f%% share %.0f%% | reverse fact in own-direction list: qs %.0f%% share %.0f%%, gain'%(k,100*w.mean(),100*d[w].sum()/d.sum(),100*rev.mean(),100*d[rev].sum()/d.sum()),ci(d,q[:,3],rev),'rest',ci(d,q[:,3],~rev))
print('=== H how common is a same-day reverse fact (same direction list), by data set, test rows')
for ds in ('ICEWS14s','ICEWS18','ICEWS05-15','GDELT','YAGO','WIKI','ICEWS14s_one','ICEWS18_one','ICEWS05-15_one'):
    a=np.unique(np.loadtxt(B+ds+'/test.txt',dtype=np.int64)[:,:4],axis=0); H={(s,o,t) for s,r,o,t in a.tolist()}; H4={tuple(v) for v in a.tolist()}
    print('%-15s any relation %.1f%%  same relation %.1f%%'%(ds,100*np.mean([(o,s,t) in H for s,r,o,t in a.tolist()]),100*np.mean([(o,r,s,t) in H4 for s,r,o,t in a.tolist()])))
print('=== I LogCL i18 at equal epochs (valid)')
h=[{e['epoch']:100*e['valid']['filt_mrr'] for e in json.load(open(L+f'liveN/listmodels3__results__logcl_i18_{a}_seed0.json'))['history'] if 'valid' in e} for a in ('released','strict')]
print({e:round(h[0][e]-h[1][e],2) for e in (5,10,15,20,26,31)},'strict best in epochs 1-16 %.2f, 1-21 %.2f, all %.2f'%tuple(max(v for e,v in h[1].items() if e<=E) for E in (16,21,99)))
