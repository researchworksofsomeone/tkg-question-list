import numpy as np
from collections import defaultdict
L='work/lcl/'; NR=230; S8=[1,4,5,12,17,19,27,114]; rng=np.random.default_rng(88)
B='work/nng/work/data/raw/data/'
names=[l.rstrip('\n').split('\t')[0].replace(' ','_') for l in open(B+'ICEWS14s/relation2id.txt')]; ix=names.index
SYM=[ix(n) for n in("Consult","Engage_in_negotiation","Sign_formal_agreement","Discuss_by_telephone","Meet_at_a_'third'_location")]
SW={ix('Make_a_visit'):ix('Host_a_visit'),ix('Provide_military_protection_or_peacekeeping'):ix('Receive_deployment_of_peacekeepers')}
print('sym',SYM,'swap',SW)
def ld(f,k='test_rank',qk=None):
    z=np.load(L+f if f[0]!='/' else f); c='test_query' in z.files
    q=z['test_query' if c else 'test_question'].astype(int).copy(); r=z['test_rank_ties_half' if c else k].astype(float)
    q[:,3]=np.unique(q[:,3],return_inverse=True)[1]; o=np.lexsort(q.T[::-1]); return q[o],100/r[o]
def ci(d,t,m=None,n=None):
    m=np.ones(len(d),bool) if m is None else m; n=t.max()+1; I=rng.integers(0,n,(5000,n))
    s,w=np.bincount(t[m],d[m],n),np.bincount(t[m],minlength=n); return '%+.2f [%.2f, %.2f]'%(d[m].mean(),*np.percentile(s[I].sum(1)/w[I].sum(1),[2.5,97.5]))
A='live/logcl_question_list_seed0__arrays__logcl_%s_seed0.npz'; B2='live2b/logcl_part2b__arrays__logcl_%s.npz'; R='liveL/listmodels__arrays__%s.npz'
P={'LogCL s0':(A%'released',A%'strict'),'LogCL s1':(B2%'orig_released_seed1',B2%'orig_strict_seed1'),'LogCL cl':(B2%'cl_released_seed0',B2%'cl_strict_seed0'),'LogCL one':(B2%'one_released_seed0',B2%'one_strict_seed0'),
 'ReTemp s0':(R%'retemp_orig_released_seed0',R%'retemp_orig_strict_seed0'),'ReTemp s1':(R%'retemp_orig_released_seed1',R%'retemp_orig_strict_seed1'),'ReTemp one s0':(R%'retemp_one_released_seed0',R%'retemp_one_strict_seed0'),
 'ReTemp one s1':('liveN/listmodels3__arrays__retemp_one_released_seed1.npz','liveN/listmodels3__arrays__retemp_one_strict_seed1.npz'),
 'DiMNet rel-strict':(R%'dimnet_orig_released_seed0',R%'dimnet_orig_strict_seed0'),'DiMNet rel-onedir':(R%'dimnet_orig_released_seed0',R%'dimnet_orig_onedir_seed0'),'DiMNet onedir-strict':(R%'dimnet_orig_onedir_seed0',R%'dimnet_orig_strict_seed0')}
X={}
print('=== A'); 
for k,(a,b) in P.items():
    (q,x),(p,y)=ld(a),ld(b); assert (q==p).all(); m=np.isin(q[:,1]%NR,S8); d=x-y; X[k]=(q,x,y)
    print('%-20s n %d %.2f / %.2f'%(k,len(q),x.mean(),y.mean()),ci(d,q[:,3]),'| 8 (%.1f/%.1f)'%(x[m].mean(),y[m].mean()),ci(d,q[:,3],m),'| oth',ci(d,q[:,3],~m),'| share8 %.0f%%'%(100*d[m].sum()/d.sum()))
z='liveM/listmodels2__arrays__retemp_i18_%s_seed0.npz'; (q,x),(p,y)=ld(z%'released'),ld(z%'strict'); assert (q==p).all()
nm=[l.rstrip('\n').split('\t')[0].replace(' ','_') for l in open(B+'ICEWS18/relation2id.txt')]; S18=[nm.index(names[i]) for i in S8+list(SW.values()) if names[i] in nm]; m=np.isin(q[:,1]%len(nm),S18); d=x-y
print('ReTemp i18 %.2f/%.2f'%(x.mean(),y.mean()),ci(d,q[:,3]),'8',ci(d,q[:,3],m),'oth',ci(d,q[:,3],~m),'share %.0f%%'%(100*d[m].sum()/d.sum()), 'n rel',len(S18))
print('S8 names',[names[i] for i in S8])
C0=ld('work/dumps/cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz'); C1=[ld(f'liveC/cogntke_onecopy__arrays__cogntke_ICEWS14_one_seed{s}_best.npz') for s in (0,1)]
print('Cogn orig %.2f one %.2f %.2f'%(C0[1].mean(),C1[0][1].mean(),C1[1][1].mean()))
print('=== ranking')
q=C0[0]; m=np.isin(q[:,1]%NR,S8)
for k in ('LogCL s0','LogCL s1','LogCL cl','ReTemp s0','ReTemp s1'):
    assert (X[k][0]==q).all()
    for j,w in ((1,'rel'),(2,'strict')): d=X[k][j]-C0[1]; print('orig',k,w,'- Cogn',ci(d,q[:,3]),'8',ci(d,q[:,3],m),'oth',ci(d,q[:,3],~m))
Q=C1[0][0]; M=np.isin(Q[:,1]%NR,S8); assert (C1[1][0]==Q).all()
for k in ('LogCL one','ReTemp one s0','ReTemp one s1'):
    for s in (0,1):
        for j,w in ((1,'rel'),(2,'strict')): d=X[k][j]-C1[s][1]; print('one',k,w,'- Cogn',s,ci(d,Q[:,3]),'8',ci(d,Q[:,3],M),'oth',ci(d,Q[:,3],~M))
print('=== B same kept questions, models trained on ORIGINAL data')
key={tuple(v):i for i,v in enumerate(q.tolist())}; idx=[]; via=0; miss=0
for s,r,o,t in Q.tolist():
    f=(s,r,o,t); i=key.get(f)
    if i is None:
        b=r%NR
        i=key.get((s,SW[b]+(0 if r>=NR else NR),o,t)) if b in SW else None
        via+=i is not None
    if i is None: miss+=1
    idx.append(-1 if i is None else i)
idx=np.array(idx); ok=idx>=0; print('kept',len(Q),'missing',miss,'via partner relation',via)
T=Q[ok,3]; mm=M[ok]; I=idx[ok]; dropped=np.ones(len(q),bool); dropped[I]=False
for k in ('LogCL s0','LogCL s1','LogCL cl','ReTemp s0','ReTemp s1'):
    for j,w in ((1,'rel'),(2,'strict')):
        d=X[k][j][I]-C0[1][I]; print(k,w,'%.2f vs %.2f'%(X[k][j][I].mean(),C0[1][I].mean()),ci(d,T),'8',ci(d,T,mm),'oth',ci(d,T,~mm))
for k,f in (('LogCL s0',A%'released'),('LogCL cl',B2%'cl_released_seed0'),('ReTemp s0',R%'retemp_orig_released_seed0'),('ReTemp s1',R%'retemp_orig_released_seed1')):
    _,y=ld(f,'test_strict_scoring_rank'); d=y[I]-C0[1][I]; print(k,'orig weights, list removed at test',ci(d,T))
print('=== retraining effect on identical kept questions (one-trained minus orig-trained)')
def ef(a,b,n): d=a[ok]-b[I]; print('%-34s %.2f -> %.2f'%(n,b[I].mean(),a[ok].mean()),ci(d,T),'8',ci(d,T,mm),'oth',ci(d,T,~mm)); return d
e={}
for s in (0,1): e['C%d'%s]=ef(C1[s][1],C0[1],'CognTKE one s%d vs orig s2'%s)
for a,b in (('LogCL one','LogCL s0'),('LogCL one','LogCL s1'),('ReTemp one s0','ReTemp s0'),('ReTemp one s1','ReTemp s1')):
    for j,w in ((2,'strict'),(1,'released')): e[a+b+w]=ef(X[a][j],X[b][j],f'{a} vs {b} {w}')
for k in e:
    if k[0]!='C': print('DiD',k,'minus Cogn mean',ci(e[k]-(e['C0']+e['C1'])/2,T),'8',ci(e[k]-(e['C0']+e['C1'])/2,T,mm))
print('=== C DiMNet: is the true answer an own-direction question subject today?')
q,x,y=X['DiMNet rel-onedir']; st=X['DiMNet rel-strict'][2]; fw=q[:,1]<NR
sub=defaultdict(set)
for (s,r,o,t),f in zip(q.tolist(),fw): sub[t,bool(f)].add(s)
own=np.array([o in sub[t,bool(f)] for (s,r,o,t),f in zip(q.tolist(),fw)]); d8=np.isin(q[:,1]%NR,S8)
deg=defaultdict(int)
for s,r,o,t in q.tolist(): deg[s,t]+=1
do=np.array([deg[o,t] for s,r,o,t in q.tolist()])
for n,m in (('all: ans already own-dir subject',own),('ans NOT own-dir subject',~own),('oth own',own&~d8),('oth not own',~own&~d8),('answer asked 1x',(do==1)&~d8),('2-3x',(do>1)&(do<4)&~d8),('4-9',(do>3)&(do<10)&~d8),('10+',(do>9)&~d8)):
    print('%-34s n %5d rel %.1f onedir %.1f strict %.1f'%(n,m.sum(),x[m].mean(),y[m].mean(),st[m].mean()),'rel-onedir',ci(x-y,q[:,3],m),'onedir-strict',ci(y-st,q[:,3],m))
_,w=ld(R%'dimnet_orig_released_seed0','test_strict_scoring_rank'); print('DiMNet - Cogn',ci(x-C0[1],q[:,3]),'released weights, strict list',ci(w-st,q[:,3]))
P2={(s,o,t) for s,r,o,t in q[fw].tolist()}; rev=np.array([((o,s,t) in P2) if r<NR else ((s,o,t) in P2) for s,r,o,t in q.tolist()])
for k in ('LogCL s0','ReTemp s0','DiMNet rel-onedir'):
    g=X[k][1]-X[k][2]; print(k,'others, same-day reverse fact',ci(g,q[:,3],~d8&rev),'none',ci(g,q[:,3],~d8&~rev))
print('=== CognTKE filter: rebuild ranks from raw top-100')
BM='data/one_row_per_event/ICEWS14_one/'
F=np.loadtxt(BM+'test_filter.txt',dtype=int)[:,:4]; 
Fq=np.loadtxt(BM+'test.txt',dtype=int)[:,:4]
def ans(a):
    a=a.copy(); a[:,3]=np.unique(a[:,3],return_inverse=True)[1]; D=defaultdict(set)
    for s,r,o,t in a.tolist(): D[s,r,t].add(o); D[o,r+NR,t].add(s)
    return D
D,Dq=ans(F),ans(Fq)
for s in (0,1):
    z=np.load(L+f'liveC/cogntke_onecopy__arrays__cogntke_ICEWS14_one_seed{s}_best.npz'); qq=z['test_query'].astype(int).copy(); qq[:,3]=np.unique(qq[:,3],return_inverse=True)[1]; tp,sc,rk=z['test_top_idx'],z['test_top_score'],z['test_rank_ties_half']
    n=bad=0; rr=[];bad2=0;fl=0
    for i,(a,r,o,t) in enumerate(qq.tolist()):
        w=np.flatnonzero(tp[i]==o); fl+=bool(D[a,r,t]&set(tp[i].tolist())-{o})
        if len(w)==0 or sc[i][w[0]]<=sc[i][-1]: continue
        v=sc[i][w[0]]
        def rank(G): h=np.array([c==o or c not in G for c in tp[i].tolist()]); return 1+(sc[i][h]>v).sum()+((sc[i][h]==v).sum()-1)/2
        n+=1; f1=rank(D[a,r,t]); bad+=abs(f1-rk[i])>1e-6; bad2+=abs(rank(Dq[a,r,t])-rk[i])>1e-6
    print('seed',s,'checked',n,'of',len(qq),'mismatch with full filter',bad,'mismatch with kept-rows-only filter',bad2,'top lists containing another true answer (raw?)',fl)
