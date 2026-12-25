# Fig 1 example, 303 Make-a-visit rows, W3 accuracy of every run on ICEWS14 (is 74.4 "above any model we ran"?), Welch test
import numpy as np, io, contextlib
src=open('experiments/verification/recompute_09.py').read().split("print('=== A recompute')")[0]; exec(src)
ds='ICEWS14s'; te,va,tr=[np.loadtxt(B+ds+f'/{x}.txt',dtype=np.int64)[:,:4] for x in ('test','valid','train')]
nr=len(N['14']); ent=[l.rstrip('\n').split('\t')[0] for l in open(B+ds+'/entity2id.txt',encoding='utf-8')]
mk,ho=N['14'].index('Make_a_visit'),N['14'].index('Host_a_visit'); H={tuple(x) for x in te.tolist()}
m=te[te[:,1]==mk]; print('Make rows',len(m),'mirror same day',sum((o,ho,s,t) in H for s,r,o,t in m.tolist()))
days=np.unique(te[:,3]); print('test t',te[:,3].min(),te[:,3].max())
Z='live/logcl_question_list_seed0__arrays__logcl_%s_seed0.npz'; (q,x),(p,y)=ld(Z%'released'),ld(Z%'strict')
i=[k for k,n in enumerate(ent) if 'Louren' in n]; j=[k for k,n in enumerate(ent) if n=='Portugal']; print([ent[k] for k in i],j)
for k in np.where(np.isin(q[:,0],i)&np.isin(q[:,2],j)&(q[:,1]==mk))[0]:
    t=days[q[k,3]]; print(q[k],'t',t,'rank with %.1f without %.1f'%(100/x[k],100/y[k]),'hosts asked',len(set(te[(te[:,3]==t)&(te[:,1]==ho),0])))
F=np.concatenate([tr,va,te]); I=F[:,[2,1,0,3]].copy(); I[:,1]+=nr; F=np.concatenate([F,I]); first={}
for s,r,o,t in F.tolist(): first[s,r,o]=min(t,first.get((s,r,o),10**9))
w3=np.array([first[s,r,o]<days[t] for s,r,o,t in q.tolist()]); print('W3 share %.1f'%(100*w3.mean()))
def show(n,f):
    try: Q,z=ld(f)
    except Exception as e: print(n,e); return
    assert (Q==q).all(); print('%-24s MRR %.2f  W3 %.2f'%(n,z.mean(),z[w3].mean()))
import glob
for f in sorted(glob.glob(L+'live*/*npz')):
    n=f.split('/')[-1]
    if 'one_' in n or 'i18' in n or 'i0515' in n: continue
    show(n[:60],f)
show('CognTKE s2',D+'cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz')
from math import sqrt
def welch(a,sa,na,b,sb,nb):
    from scipy import stats; return stats.ttest_ind_from_stats(a,sa,na,b,sb,nb,equal_var=False)
print(welch(47.61,.14,4,45.85,.22,3),welch(53.27,.09,4,50.91,1.26,3))
Q=fix(allq(ds)) if 'allq' in globals() else None
a=np.loadtxt(B+ds+'/test.txt',dtype=np.int64)[:,:4]; c=a[:,[2,1,0,3]].copy(); c[:,1]+=nr; Q=np.concatenate([a,c]); Q=fix(Q[np.argsort(Q[:,3],kind='stable')]); o=np.lexsort(Q.T[::-1]); assert (Q[o]==q).all()
for arm in ('strict','indep'):
    for s in (0,1):
        for g in glob.glob(G+f'{ds}_{arm}_{s}.json.test_rr.npy'): z=100*np.load(g)[o]; print('small',arm,s,'%.2f W3 %.2f'%(z.mean(),z[w3].mean()))
print('--- fourth FreqDiff seed, LogCL Table III ranks')
for d,k in (('ICEWS14',(46.47,39.02,47.23,39.90)),('ICEWS18',(35.46,29.93,35.62,30.61))):
    v=[(100/np.load(D+f'bestofk_audit__arrays__freqdiff_{d}_seed{s}.npz')['FR'][0].astype(float)).mean() for s in (1,2,3,2026)]
    print(d,'FreqDiff s1,2,3,2026',np.round(v,2),'minus s2026: LogCL %.2f/%.2f Re-Temp %.2f/%.2f'%tuple(a-v[3] for a in k))
T={'RE-NET':(36.93,28.81),'CyGNet':(35.05,24.93),'TANGO':(36.80,28.68),'xERTE':(40.02,29.98),'TITer':(40.87,29.98),'RE-GCN':(40.39,30.58),'CEN':(42.20,31.50),'TiRGN':(44.04,33.66),'RETIA':(42.76,32.43),'CENET':(39.02,27.85)}
for n,(a,b) in T.items(): print('%-8s strict LogCL minus it: %+.2f %+.2f | released: %+.2f %+.2f'%(n,39.02-a,29.93-b,46.47-a,35.46-b))
