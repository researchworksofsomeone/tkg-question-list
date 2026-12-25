# trained LogCL (released arm, ICEWS14, seed 0), no retraining: test MRR when the names on the day's list are changed
import ev,pickle,torch,numpy as np,time; torch.set_num_threads(1); torch.Tensor.cuda=lambda s,*a,**k:s
R=ev.LogCLControls('work/ctl/LogCL','work/lst/N3/w/shims_tirgn','ICEWS14s',0,'cpu','released',print)
import io; torch.storage._load_from_bytes=lambda b: torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
import glob
for a in('released','strict'):
    st=pickle.load(open(glob.glob(f'work/lcl/liveN/listmodels3__ckpt__logcl_i18_{a}_seed0_*__logcl.pkl')[0],'rb')); ev.load_weights(R.model,st['best_state']); t=time.time()
    r,d=R.evaluate('test',arm=a); np.savez_compressed(f'R18/lw_{a}.npz',test_rank=d['rank'],test_question=d['question']); print(f"LogCL {a} one-row ICEWS18 test, original weights: MRR {100*r['half_mrr']:.2f} | {time.time()-t:.0f}s",flush=True)
