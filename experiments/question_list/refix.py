"""LogCL's test() builds the global graph from training AND validation facts (its (s, r) lookup is from training only).
Our harness used training facts only. Rescore every saved best model both ways. usage: refix.py bucket-path ..."""
import sys,os,io,pickle,json,time; sys.path.insert(0,'work'); sys.path.insert(0,'work/ctl')
import numpy as np, torch; torch.set_num_threads(1); torch.Tensor.cuda=lambda s,*a,**k:s
import ev; from huggingface_hub import HfApi
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if m=='torch.storage' and n=='_load_from_bytes': return lambda b: torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
        return super().find_class(m,n)
class TestPast:
    """before(k): facts before step k0 (train + valid); released(): their two-hop lookup sees training facts only."""
    def __init__(s,full,k0,tr): s.full,s.k0,s.tr=full,k0,tr
    def before(s,k): return s.full.before(s.k0)
    def released(s,k,q,subj):
        a,b=s.full.before(s.k0),s.tr.before(len(s.tr.snaps)); R2=s.tr.R2; sr=np.unique(q[:,0].astype(np.int64)*R2+q[:,1])
        two=b[np.isin(b[:,0]*R2+b[:,1],sr),2]; return a[np.isin(a[:,0],np.union1d(two,subj))]
A=HfApi(token=os.environ["HF_TOKEN"]); W='results/list_controls/refix/'; os.makedirs(W,exist_ok=True)
DS={'orig':'ICEWS14','i18':'ICEWS18','one18':'ICEWS14s','one':'SMALL','cl':'ICEWS14'}
for p in sys.argv[1:]:
    u=p.split('/')[-2].rsplit('_',1)[0].replace('_ICEWS14_','_').replace('_SMALL_','_').replace('logcl_released','logcl_orig_released').replace('logcl_strict','logcl_orig_strict')
    if os.path.exists(W+u+'.json'): continue
    _,d,arm,_=u.split('_'); f=W+u+'.pkl'; A.download_bucket_files(os.environ["HF_BUCKET"],[(p,f)]); st=U(open(f,'rb')).load(); os.remove(f); t=time.time()
    R=ev.LogCLControls('work/ctl/LogCL','work/lst/N3/w/shims_tirgn',DS[d],0,'cpu',arm,lambda *a:None,**({'use_cl':True} if d=='cl' else {})); ev.load_weights(R.model,st['best_state'])
    out={'unit':u,'best_epoch':st['best_epoch']}; res={}
    for nm in('ours','theirs'):
        if nm=='theirs': n=len(R.train)+len(R.valid); R.past=TestPast(ev.PastFacts(R.train+R.valid,R.NE,R.NR),n,ev.PastFacts(R.train,R.NE,R.NR))
        e,du=R.evaluate('test'); out[nm]=100*e['half_mrr']; res[nm]=du['rank']; q=du['question']
    np.savez_compressed(W+u+'.npz',question=q,**res); json.dump(out,open(W+u+'.json','w')); print(u,'ours %.2f theirs %.2f'%(out['ours'],out['theirs']),'%.0fs'%(time.time()-t),flush=True)
