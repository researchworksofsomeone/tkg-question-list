# trained LogCL (released arm, ICEWS14, seed 0), no retraining: test MRR when the names on the day's list are changed
import ev,pickle,torch,numpy as np,time; torch.set_num_threads(2); torch.Tensor.cuda=lambda s,*a,**k:s
R=ev.LogCLControls('work/ctl/LogCL','work/lst/N3/w/shims_tirgn','ICEWS14',0,'cpu','aligned',print)
import io; torch.storage._load_from_bytes=lambda b: torch.load(io.BytesIO(b),map_location='cpu',weights_only=False)
st=pickle.load(open('work/lcl/live/logcl_question_list_seed0__ckpt__logcl_released_ICEWS14_seed0_d0195a99__logcl.pkl','rb')); ev.load_weights(R.model,st['best_state'])
nine=ev.nine_ids('work/ctl/LogCL/data/ICEWS14')
for a in('released','aligned','nine','placebo','shuffled','strict'):
    t=time.time(); r,d=R.evaluate('test',arm=a); n=np.isin(d['question'][:,1]%R.NR,nine); x=100/d['rank']; print(f"{a:9s} MRR {x.mean():.2f} | nine {x[n].mean():.2f} others {x[~n].mean():.2f} | {time.time()-t:.0f}s",flush=True)
