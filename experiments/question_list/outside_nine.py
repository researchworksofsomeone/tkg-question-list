"""Released list models minus CognTKE / FreqDiff on questions outside the nine two-row relations; day-block intervals (#228)."""
import numpy as np, pickle, glob
D='work/dumps/'; W='results/list_controls/refix/logcl_'; LR='results/list_controls/'
RAW='work/nng/work/data/raw/data/'; NM=("Consult","Make a visit","Host a visit","Engage in negotiation","Sign formal agreement","Discuss by telephone","Meet at a 'third' location","Provide military protection or peacekeeping","Receive deployment of peacekeepers")
nz=lambda q:np.c_[q[:,:3],np.unique(q[:,3],return_inverse=True)[1]].astype(int)
for ds,raw,tag in (('ICEWS14','ICEWS14s','orig'),('ICEWS18','ICEWS18','i18')):
    nm=[l.rstrip('\n').split('\t')[0].replace('_',' ') for l in open(RAW+raw+'/relation2id.txt')]; NR=len(nm); ids=[i for i,x in enumerate(nm) if x in NM]
    E=pickle.load(open(D+f'closure_ensemble__arrays__ensemble_{ds}.pkl','rb')); q=nz(np.asarray(E['test_q'])); key={tuple(x):i for i,x in enumerate(q.tolist())}
    def put(p,r):
        x=np.full(len(q),np.nan); x[[key[tuple(v)] for v in nz(np.asarray(p)).tolist()]]=r; assert not np.isnan(x).any(); return x
    H={f'FreqDiff {s}':1/np.load(D+f'bestofk_audit__arrays__freqdiff_{ds}_seed{s}.npz')['FR'][0].astype(float) for s in (1,2,3,2026)}
    if ds=='ICEWS14': z=np.load(D+'cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz'); H['CognTKE 2']=put(z['test_query'],1/z['test_rank_ties_half'])
    L={}
    for s in (0,1,2):
        z=np.load(W+f'{tag}_released_seed{s}.npz'); L[f'LogCL {s}']=put(z['question'],1/z['ours'])
        f=[p for p in glob.glob(LR+f'*retemp_{tag}_released_seed{s}.npz')+glob.glob(f'work/lcl/liveL/*retemp_{tag}_released_seed{s}.npz')]; assert f,(ds,s); z=np.load(f[0]); L[f'Re-Temp {s}']=put(z['test_question'],1/z['test_rank'])
    if ds=='ICEWS14': z=np.load(LR+'dyhist/dyhist_orig_released_seed0.npz'); L['DyHist 0']=put(z['test_question'],1/z['test_rank'])
    out=~np.isin(q[:,1]%NR,ids); t=q[:,3]; T=t.max()+1; I=np.random.default_rng(0).integers(0,T,(4000,T)); print(ds,len(ids),'outside the nine %.1f%%'%(100*out.mean()),{k:round(100*v.mean(),2) for k,v in {**H,**L}.items()})
    R=[]
    for a in L:
        for h in H:
            def ci(m): d=100*(L[a]-H[h])[m]; w=np.bincount(t[m],minlength=T)[I].sum(1); return (d.mean(),*np.percentile(np.bincount(t[m],d,T)[I].sum(1)/w,[2.5,97.5]))
            R.append((h[:4],*ci(out),*ci(~out))); print('  %-10s - %-13s outside %+.2f [%+.2f, %+.2f] | nine %+.2f'%(a,h,*R[-1][1:5]))
    for g in sorted({r[0] for r in R}): v=[r for r in R if r[0]==g]; print(ds,g,'pairs',len(v),'outside %.2f to %.2f'%(min(r[1] for r in v),max(r[1] for r in v)),'intervals reaching zero',sum(r[3]>=0 for r in v),'| nine %.1f to %.1f'%(min(r[4] for r in v),max(r[4] for r in v)))
