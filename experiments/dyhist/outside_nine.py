import numpy as np,pickle,json
D='work/dumps/'
te=np.loadtxt('work/nng/work/data/raw/data/ICEWS14s/test.txt',dtype=np.int64)[:,:4]; tt=np.unique(te[:,3]); te[:,3]=np.searchsorted(tt,te[:,3])
b=te[:,[2,1,0,3]].copy(); b[:,1]+=230; Q=np.concatenate([te,b]); Q=Q[np.argsort(Q[:,3],kind='stable')]; key={tuple(q):i for i,q in enumerate(Q.tolist())}
D8=np.isin(Q[:,1]%230,[1,4,5,12,17,19,27,114]); M={}
E=pickle.load(open(D+'closure_ensemble__arrays__ensemble_ICEWS14.pkl','rb')); q=E['test_q'].astype(int).copy(); q[:,3]=np.searchsorted(np.unique(q[:,3]),q[:,3]); print({k:np.shape(v) for k,v in E.items()}); r=np.asarray(E['test_rank'],float); ix=np.array([key[tuple(x)] for x in q.tolist()]); x=np.zeros(len(Q)); x[ix]=r; M['ours (strict, 4-seed ensemble)']=x
for n,f in (('CognTKE s2','cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz'),('FreqDiff s1','bestofk_audit__arrays__freqdiff_ICEWS14_seed1.npz'),('NADEx s1','bestofk_audit__arrays__nadex_ICEWS14_seed1.npz')):
    z=np.load(D+f,allow_pickle=True); print(n,{k:z[k].shape for k in z.files})
def put(q,rr):
    q=np.asarray(q).astype(int).copy(); q[:,3]=np.searchsorted(np.unique(q[:,3]),q[:,3]); x=np.full(len(Q),np.nan); x[[key[tuple(v)] for v in q.tolist()]]=rr; assert not np.isnan(x).any(); return x
z=np.load(D+'cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz'); M['CognTKE s2 (strict)']=put(z['test_query'],1/z['test_rank_ties_half'])
o=E['test_q']
for n,f in (('FreqDiff s1 (strict)','bestofk_audit__arrays__freqdiff_ICEWS14_seed1.npz'),('NADEx s1 (strict)','bestofk_audit__arrays__nadex_ICEWS14_seed1.npz')):
    v=1/np.load(D+f)['FR'][0].astype(float); print(n,'mean',v.mean(),'corr with ours',np.corrcoef(v,np.asarray(E['test_rank'],float))[0,1]); M[n]=put(o,v)
z=np.load('work/lcl/live/logcl_question_list_seed0__arrays__logcl_released_seed0.npz'); M['LogCL s0 (sees list)']=put(z['test_question'],1/z['test_rank'])
z=np.load('work/lcl/liveL/listmodels__arrays__retemp_orig_released_seed0.npz'); M['Re-Temp']=put(z['test_question'],1/z['test_rank'])
z=np.load('work/lcl/liveL/listmodels__arrays__retemp_orig_strict_seed0.npz'); M['Re-Temp strict']=put(z['test_question'],1/z['test_rank'])
n=31; I=np.random.default_rng(0).integers(0,n,(4000,n)); al=np.ones(len(Q),bool)
def ci(x,m): S,W=np.bincount(Q[m,3],x[m],n),np.bincount(Q[m,3],minlength=n); z=S[I].sum(1)/W[I].sum(1); return '%+.2f [%.2f, %.2f]'%(100*x[m].mean(),*(100*np.percentile(z,[2.5,97.5])))

q0=None
for a in ('released','strict'):
    z=np.load(f'results/list_controls/dyhist/dyhist_orig_{a}_seed0.npz'); M['DyHist '+a]=put(z['test_question'],1/z['test_rank'])
for k in M: print('%-32s %.2f'%(k,100*M[k].mean()))
z=np.load('results/list_controls/refix/logcl_orig_strict_seed0.npz'); M['LogCL strict']=put(z['question'],1/z['ours'])


W={}
for s_ in (0,1,2):
    z=np.load(f'results/list_controls/refix/logcl_orig_released_seed{s_}.npz'); W[f'LogCL {s_}']=put(z['question'],1/z['ours'])
W['Re-Temp 0']=M['Re-Temp']; W['DyHist 0']=M['DyHist released']
H={'CognTKE s2':M['CognTKE s2 (strict)']}
for sd in ('1','2','3','2026'): H['FreqDiff '+sd]=put(o,1/np.load(D+f'bestofk_audit__arrays__freqdiff_ICEWS14_seed{sd}.npz')['FR'][0].astype(float))
for a in W:
    for h in H: x=W[a]-H[h]; print(a,'-',h,'nine',ci(x,D8),'| other',ci(x,~D8))
