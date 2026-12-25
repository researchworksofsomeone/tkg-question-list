"""No training: the ICEWS18 weights trained on original data (GPU runs of Dec 22), scored on the one-row ICEWS18 test set. Paired by question
with their scores on the original test set. usage: ev18.py"""
import torch,sys,pickle,json,numpy as np; torch.set_num_threads(int(sys.argv[1])); torch.Tensor.cuda=lambda s,*a,**k:s
import ev,glob,io,time
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if m=='torch.storage' and n=='_load_from_bytes': return lambda b: torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
        return super().find_class(m,n)
D={'orig':'work/lcl/LogCL/data/ICEWS18','one':'work/ctl/LogCL/data/ICEWS14s'}
for a in('released','strict'):
    st=U(open(glob.glob(f'work/lcl/liveM/*ckpt__retemp_i18_{a}_seed0_*state.pkl')[0],'rb')).load()
    R=ev.LIST_MODELS['retemp']('work/lst/N3/w/retemp','work/lst/N3/w/shims_tirgn',D['one'],0,'cpu',a); R.model.load_state_dict(st['best_state']); t=time.time()
    te,d=R.evaluate('test'); print(a,'one-row test, original weights: %.2f'%(100*te['half_mrr']),'%.0fs'%(time.time()-t),flush=True); np.savez_compressed(f'R18/w_{a}.npz',**{f'test_{k}':v for k,v in d.items()})
