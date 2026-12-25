# real-data trial on CPU: Re-Temp on full ICEWS14 with one control list. usage: tr.py ARM SEED
import sys,os,pickle,time,torch; arm,seed=sys.argv[1],int(sys.argv[2]); torch.set_num_threads(int(sys.argv[3])); torch.Tensor.cuda=lambda s,*a,**k:s
import ev,json,numpy as np
class Ck:
    f=f'work/ctl/R18/ck_{arm}_{seed}.pkl'; t=time.time()
    def load(s,n): return pickle.load(open(s.f,'rb')) if os.path.exists(s.f) else None
    def save(s,n,o): pickle.dump(o,open(s.f+'.t','wb')); os.replace(s.f+'.t',s.f); s.t=time.time()
    def due(s,n): return time.time()-s.t>300
r,d=ev.run_list_model('retemp','work/lst/N3/w/retemp','work/lst/N3/w/shims_tirgn','work/ctl/LogCL/data/ICEWS14s','one18',seed,arm,lambda *a:print(*a,flush=True),Ck(),'cpu',15)
json.dump(r,open(f'work/ctl/R18/res_{arm}_{seed}.json','w')); np.savez_compressed(f'work/ctl/R18/arr_{arm}_{seed}.npz',**{f'{k}_{a}':v for k,x in d.items() for a,v in x.items()})
