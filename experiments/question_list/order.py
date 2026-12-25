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
import os
f='work/lcl/live/logcl_question_list_seed0__arrays__logcl_strict_seed0.npz'
if os.path.exists(f): z=np.load(f); M['LogCL s0 without list']=put(z['test_question'],1/z['test_rank'])
M['small net (strict)']=np.load('work/fs/T_strict_0.npy'); M['small net + list']=np.load('work/fs/T_indep_0.npy')
n=31; I=np.random.default_rng(0).integers(0,n,(4000,n)); al=np.ones(len(Q),bool)
def ci(x,m): S,W=np.bincount(Q[m,3],x[m],n),np.bincount(Q[m,3],minlength=n); z=S[I].sum(1)/W[I].sum(1); return '%+.2f [%.2f, %.2f]'%(100*x[m].mean(),*(100*np.percentile(z,[2.5,97.5])))
print('corr small/ours',np.corrcoef(M['small net (strict)'],M['ours (strict, 4-seed ensemble)'])[0,1])
for k,v in M.items(): print('%-32s all %.2f | stored twice %.2f | other %.2f'%(k,100*v.mean(),100*v[D8].mean(),100*v[~D8].mean()))
for k in M:
    if k!='LogCL s0 (sees list)': x=M['LogCL s0 (sees list)']-M[k]; print('LogCL -',k,'all',ci(x,al),'| twice',ci(x,D8),'| other',ci(x,~D8))
print('=== strict LogCL vs others')
s=M['LogCL s0 without list']
for k in M:
    if k!='LogCL s0 without list': x=s-M[k]; print('strictLogCL -',k,'all',ci(x,al),'| twice',ci(x,D8),'| other',ci(x,~D8))
