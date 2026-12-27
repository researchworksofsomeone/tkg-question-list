"""independent recomputation from saved ranks and raw data (one core, numpy only)."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, glob, json
from collections import defaultdict
L=''; LC=L+'results/list_controls/'; LM=L+'results/list_models/'; D='work/nng/work/data/raw/data/'; A='work/tgb2/aud/'
def one(name):
    g=sorted(set(glob.glob(LC+f'*arrays__{name}.npz')+glob.glob(LM+f'*arrays__{name}.npz')+glob.glob(f'work/lcl/live*/*arrays__{name}.npz')))
    if not g: return None
    z=np.load(g[0]); q=z['test_question'].astype(int).copy(); q[:,3]=np.unique(q[:,3],return_inverse=True)[1]; return q,100/z['test_rank'].astype(float)
def mrr(n): x=one(n); return None if x is None else x[1].mean()
def ci(num,den,t,f,B=5000,seed=1):   # f maps resampled sums to a statistic
    n=t.max()+1; I=np.random.default_rng(seed).integers(0,n,(B,n)); return np.percentile(f(*[np.bincount(t,v,n)[I].sum(1) for v in num],*[np.bincount(t,v.astype(float),n)[I].sum(1) for v in den]),[2.5,97.5])
def rows(p): return np.unique(np.loadtxt(p,dtype=np.int64,usecols=(0,1,2,3)),axis=0)
def rates(tr,NR):
    P=defaultdict(set); c=np.zeros(NR); any_=np.zeros(NR); hit=defaultdict(int)
    for s,r,o,t in tr.tolist(): P[s,o,t].add(r)
    for s,r,o,t in tr.tolist():
        x=P.get((o,s,t),()); c[r]+=1; any_[r]+=bool(x)
        for y in x: hit[r,y]+=1
    best=np.zeros(NR)
    for (r,y),h in hit.items(): best[r]=max(best[r],h/c[r])
    return c,best,any_/np.maximum(c,1)
print('== Seeds, changed lists and other data (MRR recomputed from ranks)')
for d in ('orig','i18'):
    for s in (0,1,2):
        a,b=mrr(f'retemp_{d}_released_seed{s}'),mrr(f'retemp_{d}_strict_seed{s}')
        if a is None or b is None: continue
        print(f'Re-Temp {d} s{s}: {a:.2f} {b:.2f} gain {a-b:+.2f}',{k:(round(v,2),'vs strict %+.2f'%(v-b),'loses %.0f%%'%(100*(a-v)/(a-b))) for k in('nine','placebo','shuffled','empty','matched','active') if (v:=mrr(f'retemp_{d}_{k}_seed{s}')) is not None})
for d in ('orig','i18'):
    for s in (0,1):
        for nm in ('released','strict','aligned'):
            for v in (f'logcl_{d}_{nm}_seed{s}',f'logcl_{nm}_seed{s}' if d=='orig' else ''):
                if v and (m:=mrr(v)) is not None: print('LogCL',v,round(m,2))
print('Re-Temp wiki',mrr('retemp_wiki_released_seed0')-mrr('retemp_wiki_strict_seed0'),'gdelt with list',mrr('retemp_gdelt_released_seed0'))
print('== One row per event and splits, ICEWS18')
tr=rows(D+'ICEWS18/train.txt'); c,best,anyr=rates(tr,256); nine=np.flatnonzero((best>=.9)&(c>=20)); half=np.flatnonzero((best>=.5)&(c>=20)&(best<.9)); half_any=np.flatnonzero((anyr>=.5)&(c>=20)&~np.isin(np.arange(256),nine)); print('nine',nine,'0.5-0.9:',half,'any-relation reverse>=0.5, not nine:',len(half_any))
names=[l.split('\t')[0] for l in open(D+'ICEWS18/relation2id.txt',encoding='utf-8')]
def srev(q):
    P=set(); S=set()
    for h,r,o,t in q.tolist(): P.add((h,o,t,r>=256)); S.add((h,t,r>=256))
    return np.array([(o,h,t,r>=256) in P for h,r,o,t in q.tolist()]),np.array([(o,t,r>=256) in S for h,r,o,t in q.tolist()])
for m in ('logcl','retemp'):
    X={(d,a):one(f'{m}_{d}_{a}_seed0') for d in('i18','one18') for a in('released','strict')}
    G={}
    for d in('i18','one18'):
        q,r=X[d,'released']; q2,s=X[d,'strict']; assert (q==q2).all(); g=r-s; k=np.isin(q[:,1]%256,nine); o=~k; rev,on=srev(q); G[d]=(q,r,s,g); n=len(g); ov=o&rev
        print(m,d,f'gain {g.mean():+.3f} | nine {100*k.mean():.1f}% gain {g[k].mean():+.2f} pts {g[k].sum()/n:.2f} | others gain {g[o].mean():+.2f} pts {g[o].sum()/n:.2f}; others+reverse asked {100*ov.mean():.1f}% gain {g[ov].mean():+.2f} pts {g[ov].sum()/n:.2f}; others on list not reverse pts {g[o&on&~rev].sum()/n:.2f}; others not on list pts {g[o&~on].sum()/n:.2f}; rel rate .5-.9 pts {g[np.isin(q[:,1]%256,half)].sum()/n:.2f}; any-reverse>=.5 pts {g[np.isin(q[:,1]%256,half_any)].sum()/n:.2f} on {100*np.isin(q[:,1]%256,half_any).mean():.1f}%')
        if d=='one18':
            pt=np.array([g[q[:,1]%256==x].sum()/n for x in range(256)]); print('   top',[(names[x][:34],round(g[q[:,1]%256==x].mean(),1),round(pt[x],2),round(best[x],2),round(anyr[x],2)) for x in np.argsort(-pt)[:5]])
    e0,e1=G['i18'][3],G['one18'][3]; print('   gone, own test sets %.1f%%'%(100*(1-e1.mean()/e0.mean())))
    key={tuple(x):i for i,x in enumerate(G['i18'][0].tolist())}; ix=np.array([key.get(tuple(x),-1) for x in G['one18'][0].tolist()]); w=ix>=0; q=G['one18'][0][w]; a,b=e0[ix[w]],e1[w]; k=np.isin(q[:,1]%256,nine)
    print('   matched n',w.sum(),'%.2f -> %.2f gone %.1f%%'%(a.mean(),b.mean(),100*(1-b.mean()/a.mean())),ci([a,b],[],q[:,3],lambda x,y:100*(1-y/x)).round(0))
    rev0,_=srev(G['i18'][0]); rv=rev0[ix[w]]
    for nm,z in(('nine',k),('others',~k),('others, reverse asked in original',~k&rv),('others, reverse not asked',~k&~rv)):
        f=lambda x,y,N:(y-x)/N; print(f'   matched {nm}: n {z.sum()} gain {a[z].mean():+.2f} -> {b[z].mean():+.2f}, change {(b-a)[z].mean():+.2f}',ci([a*z,b*z],[z],q[:,3],f).round(2),'| released %.2f->%.2f strict %.2f->%.2f'%tuple(v[z].mean() for v in(G['i18'][1][ix[w]],G['one18'][1][w],G['i18'][2][ix[w]],G['one18'][2][w])))
print('== GDELT rule')
z=np.fromfile(A+'GDELT.out',dtype=np.dtype([('i','i4',4),('m','f4',3)])); I=z['i']; M=100*z['m'].astype(float); fl=I[:,3]; mir=(fl&1)>0; inl=(fl&2)>0; rev=(fl&4)>0; t=np.unique(I[:,0],return_inverse=True)[1]; e=M[:,2]-M[:,0]; one_=np.ones(len(e))
print('hist/yest/day',M.mean(0).round(2),'gain %.3f'%e.mean(),'step CI',ci([e],[one_],t,lambda a,n:a/n).round(2),'steps',t.max()+1,'blocks of 24 steps (6 h) CI',ci([e],[one_],t//24,lambda a,n:a/n).round(2),'mirrored %.1f%%, on list %.1f%%'%(100*mir.mean(),100*inl[mir].mean()))
print('== GDELT small network, joined to the rule output by step and order')
x,y=[np.load(L+f'experiments/question_list_breadth/out/net_GDELT_{a}_0.npz') for a in('indep','strict')]; assert (x['day']==y['day']).all(); dd=np.unique(x['day']); w=np.isin(I[:,0],dd); assert w.sum()==len(x['day']) and (I[w,0]==x['day']).all()
g=100*(x['rr'].astype(float)-y['rr']); T=np.unique(x['day'],return_inverse=True)[1]; o1=np.ones(len(g)); print('with %.2f without %.2f gain %+.3f'%(100*x['rr'].mean(),100*y['rr'].mean(),g.mean()),'step CI',ci([g],[o1],T,lambda a,n:a/n).round(2),'steps',len(dd),'6h blocks',ci([g],[o1],T//6,lambda a,n:a/n).round(2))
print('sanity: corr of network without list and rule history rr %.2f'%np.corrcoef(y['rr'],M[w,0])[0,1],'rule gain on the same questions %.2f'%e[w].mean())
for nm,k in(('mirrored',mir[w]),('others',~mir[w]),('others, reverse asked',~mir[w]&rev[w]),('others, reverse not asked',~mir[w]&~rev[w])): print(f'   {nm}: {100*k.mean():.1f}% gain {g[k].mean():+.2f} points {g[k].sum()/len(g):.2f} ({100*g[k].sum()/g.sum():.0f}%)')
print('== GDELT raw: span and mirror rates'); R=rows(D+'GDELT/test.txt'); tg=rows(D+'GDELT/train.txt'); ts=np.unique(R[:,3]); print('test steps',len(ts),'step',np.diff(ts).min(),'days at 15 min',len(ts)*15/1440)
c,b,an=rates(tg,240); gn=[l.split('\t')[0] for l in open(D+'GDELT/relation2id.txt',encoding='utf-8')]; print([(gn[r],int(c[r]),round(b[r],3),round(100*(R[:,1]==r).mean(),2)) for r in np.flatnonzero((b>=.9)&(c>=20))]); print('next highest',sorted([(round(b[r],2),gn[r],round(100*(R[:,1]==r).mean(),2)) for r in range(240) if c[r]>=20 and b[r]<.9],reverse=True)[:6])
print('== EXTRA'); print('GDELT rates exact',[(gn[r],round(b[r],4)) for r in np.argsort(-b)[:8] if c[r]>=20])
rl=I[w,2]; pt=[(gn[r],round(100*(rl==r).mean(),1),round(g[rl==r].mean(),1),round(g[rl==r].sum()/len(g),2),round(b[r],2)) for r in range(240) if (rl==r).any()]; print('GDELT net, points by relation (code, share %, gain, points, mirror rate)',sorted(pt,key=lambda v:-v[3])[:9])
for th in(.5,.8): k=(b[rl]>=th); print('  relations mirrored at >=',th,': %.1f%% of questions, %.0f%% of the network gain'%(100*k.mean(),100*g[k].sum()/g.sum()))
q,r=one('retemp_wiki_released_seed0'); _,s=one('retemp_wiki_strict_seed0'); print('WIKI Re-Temp',(r-s).mean().round(3),ci([r-s],[np.ones(len(r))],q[:,3],lambda a,n:a/n).round(2),'steps',q[:,3].max()+1)
# What would rule 2 have given had the other relations kept their original gain on the same questions?
for m,go,gn9,frac,tot in(('LogCL',1.343,.90,.141,5.528),('Re-Temp',.95,.48,.141,5.001)): v=go*(1-frac)+gn9*frac; print(m,'counterfactual one-row gain %.2f, %.0f%% gone'%(v,100*(1-v/tot)))
for sd,seeds in(('orig',(0,1,2)),('i18',(0,1))): print('Re-Temp means',sd,[round(np.mean([mrr(f'retemp_{sd}_{a}_seed{x}') for x in seeds]),2) for a in('released','strict')])
for n in('YAGO','WIKI','tkgl-smallpedia','tkgl-polecat','tkgl-icews'):
    z=np.memmap(A+n+'.out',dtype=np.dtype([('i','i4',4),('m','f4',3)]),mode='r'); m=np.asarray(z['m']).mean(0,dtype=float)*100; print(n,len(z),m.round(2),'mirrored %.1f%%'%(100*(np.asarray(z['i'][:,3])&1).mean()))
def nm(d): 
    e={int(l.split('\t')[1]):l.split('\t')[0] for l in open(D+d+'/entity2id.txt',encoding='utf-8') if '\t' in l}; r={int(l.split('\t')[1]):l.split('\t')[0].replace('_',' ') for l in open(D+d+'/relation2id.txt',encoding='utf-8') if '\t' in l}; return e,r
try:
    e4,r4=nm('ICEWS14s'); e5,r5=nm('ICEWS05-15'); a4=np.concatenate([rows(D+f'ICEWS14s/{x}.txt') for x in('train','valid','test')]); a5=np.concatenate([rows(D+f'ICEWS05-15/{x}.txt') for x in('train','valid','test')])
    d5=a5[:,3]//(24 if a5[:,3].max()>5000 else 1); d4=a4[:,3]//(24 if a4[:,3].max()>400 else 1); off=(np.datetime64('2014-01-01')-np.datetime64('2005-01-01')).astype(int)
    S5={(e5[s].replace('_',' '),r5[r],e5[o].replace('_',' '),t) for (s,r,o),t in zip(a5[:,:3].tolist(),d5.tolist())}; print('ICEWS14 rows also in ICEWS05-15: %.1f%%'%(100*np.mean([(e4[s].replace('_',' '),r4[r],e4[o].replace('_',' '),t+off) in S5 for (s,r,o),t in zip(a4[:,:3].tolist(),d4.tolist())])))
except Exception as ex: print('overlap check not possible:',repr(ex))
try:
    from collections import Counter
    K5=defaultdict(list)
    for (s,r,o),t in zip(a5[:,:3].tolist(),d5.tolist()): K5[e5[s].replace('_',' ').lower(),r5[r].lower(),e5[o].replace('_',' ').lower()].append(t)
    C=Counter(); 
    for (s,r,o),t in zip(a4[:,:3].tolist(),d4.tolist()): C.update({x-t for x in K5.get((e4[s].replace('_',' ').lower(),r4[r].lower(),e4[o].replace('_',' ').lower()),())})
    print('best day offsets, share of ICEWS14 rows found in ICEWS05-15',[(k,round(v/len(a4),3)) for k,v in C.most_common(3)],'max days',d4.max(),d5.max(),'names shared',round(np.mean([v.replace('_',' ').lower() in {x.replace('_',' ').lower() for x in e5.values()} for v in list(e4.values())[:800]]),2))
except Exception as ex: print(repr(ex))
