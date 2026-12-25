import sys; sys.path.insert(0,'experiments/question_list_breadth'); import listcheck as LC
import ev,pickle,torch,numpy as np,time,io,glob,json; torch.set_num_threads(1); torch.Tensor.cuda=lambda s,*a,**k:s
from collections import defaultdict
torch.storage._load_from_bytes=lambda b: torch.load(io.BytesIO(b),map_location='cpu',weights_only=False); out={}
for arm in ('released','strict'):
    R=ev.LogCLControls('work/ctl/LogCL','work/lst/N3/w/shims_tirgn','ICEWS14',0,'cpu',arm,print); ev.load_weights(R.model,pickle.load(open(glob.glob(f'work/lcl/live/*logcl_{arm}_ICEWS14_seed0_*__logcl.pkl')[0],'rb'))['best_state']); R.model.eval()
    L=len(R.train)+len(R.valid); days,truth,where=[],defaultdict(list),{}
    for k,x in enumerate(R.test[:20]):
        for d in R.directions(x)[:1]:   # forward questions: their global graph is built from the forward subjects
            days.append(np.c_[d[:,:2],np.full(len(d),k)])
            for s,r,o in d[:,:3].tolist():
                if o not in truth[s,r,k]: truth[s,r,k].append(o)
    A=R.all_days
    def score(q,k):
        q=np.asarray(q); f=np.c_[q[:,:2],np.zeros(len(q),np.int64)]; fwd=f if q[0,1]<R.NR else np.zeros((0,3),np.int64)
        t=torch.from_numpy(f).long(); gl=R.glist(A[L+k-R.args.test_history_len:L+k]); K=len(R.train)
        with torch.no_grad():
            if arm=='released': g=R.graph(K,f,f[:,0],'released'); return R.model.predict(R.pairs(f),g,k,gl,R.NR,R.static,t,True)[1].numpy()
            g=R.graph(K,f,f[:,0],'strict'); return R.strict_scores(t,g,k,gl,False).numpy()
    a=time.time(); out['LogCL '+arm]=LC.model_report(score,days,truth,R.NE,per_day=10,n_days=6); print('LogCL',arm,out['LogCL '+arm],'%.0fs'%(time.time()-a),flush=True)
