"""No training: Re-Temp's released weights scored under each control list (test-time change only)."""
import torch,sys,pickle,json,numpy as np,glob,io,time; torch.set_num_threads(1); torch.Tensor.cuda=lambda s,*a,**k:s
import ev
class U(pickle.Unpickler):
    def find_class(s,m,n):
        if m=='torch.storage' and n=='_load_from_bytes': return lambda b: torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
        return super().find_class(m,n)
P={'ICEWS14':'work/lcl/liveL/listmodels__ckpt__retemp_orig_released_seed0_*state.pkl','ICEWS18':'work/lcl/liveM/listmodels2__ckpt__retemp_i18_released_seed0_*state.pkl'}
for ds,p in P.items():
    data='work/lcl/LogCL/data/'+ds; nine=ev.nine_ids(data)
    R=ev.ReTempControls('work/lst/N3/w/retemp','work/lst/N3/w/shims_tirgn',data,0,'cpu','released'); R.model.load_state_dict(U(open(glob.glob(p)[0],'rb')).load()['best_state'])
    for a in('released','nine','placebo','shuffled','active','matched','empty','strict'):
        t=time.time(); te,d=R.evaluate('test',arm=a); x=100/d['rank']; m=np.isin(d['question'][:,1]%R.NR,nine)
        print(f"{ds} {a:9s} MRR {x.mean():.2f} | nine {x[m].mean():.2f} others {x[~m].mean():.2f} | {time.time()-t:.0f}s",flush=True)
