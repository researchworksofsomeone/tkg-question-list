"""Real-data test of listcheck on trained models: Re-Temp released and strict, LogCL released and strict (ICEWS14, seed 0)."""
import sys,time; sys.path.insert(0,'experiments/question_list_breadth'); import listcheck as LC
import torch,pickle,glob,io,json,numpy as np; torch.set_num_threads(1); torch.Tensor.cuda=lambda s,*a,**k:s
import ev; from collections import defaultdict
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if m=='torch.storage' and n=='_load_from_bytes': return lambda b: torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
        return super().find_class(m,n)
D='work/lcl/LogCL/data/ICEWS14'; X={n:np.loadtxt(D+f'/{n}.txt',dtype=np.int64)[:,:4] for n in('train','test')}; print('ICEWS14 data',LC.data_report(X['train'],X['test']),flush=True)
O='work/nng/work/data/raw/data/ICEWS14s_one/'; Y={n:np.loadtxt(O+f'{n}.txt',dtype=np.int64)[:,:4] for n in('train','test')}; print('one row per event',LC.data_report(Y['train'],Y['test']),flush=True)
out={}
for arm in ('released','strict'):
    R=ev.ReTempControls('work/lst/N3/w/retemp','work/lst/N3/w/shims_tirgn',D,0,'cpu',arm); R.model.load_state_dict(U(open(glob.glob(f'work/lcl/liveL/listmodels__ckpt__retemp_orig_{arm}_seed0_*state.pkl')[0],'rb')).load()['best_state']); R.model.eval(); M=R.m['utils']
    days,truth=[],defaultdict(list)
    for i in R.split('test'):
        for f in (R.days[i],R.inv(R.days[i])):
            days.append(np.c_[f[:,:2],np.full(len(f),i)])
            for s,r,o in f[:,:3].tolist():
                if o not in truth[s,r,i]: truth[s,r,i].append(o)
    cache={}
    def score(q,i):
        q=np.asarray(q); k=int(q[0,1]>=R.NR)
        if i not in cache: cache[i]=R.inputs(i,'strict')
        gl,tl,e=cache[i]; f=np.c_[q[:,0],q[:,1],np.zeros(len(q),np.int64)]
        if arm=='released':
            e=list(e); e[k]=M.sparse_mx_to_torch_sparse_tensor(M.get_entity_related_relation(np.c_[f,f[:,:1]*0],R.NE,R.NR))
        d=np.array([[0,k and 0 or R.NR,0]]); t=[None,None]; t[k]=torch.from_numpy(f).long(); t[1-k]=torch.from_numpy(d).long()
        with torch.no_grad(): p=torch.log(R.model.predict(gl,tl,t[0],t[1],e[0],e[1]))
        return (p[:len(f)] if k==0 else p[1:]).numpy()
    a=time.time(); y=score(days[1],int(days[1][0,2])); z=R.scores(int(days[1][0,2]),arm)[1].detach().numpy(); print(arm,'wrapper equals the test code: max difference %.1e'%abs(y-z).max(),flush=True)
    out['Re-Temp '+arm]=LC.model_report(score,days,truth,R.NE,per_day=10,n_days=6); print('Re-Temp',arm,out['Re-Temp '+arm],'%.0fs'%(time.time()-a),flush=True)
json.dump(out,open('work/ctl/lc_retemp.json','w'),indent=1)
