"""Test on one-row ICEWS18 at one common epoch, trained from scratch on CPU. usage: fin18.py EPOCH ARM"""
import torch,sys,pickle,numpy as np; torch.set_num_threads(2); torch.Tensor.cuda=lambda s,*a,**k:s
import ev
e,a=sys.argv[1:]; R=ev.LIST_MODELS['retemp']('work/lst/N3/w/retemp','work/lst/N3/w/shims_tirgn','work/ctl/LogCL/data/ICEWS14s',0,'cpu',a)
R.model.load_state_dict(pickle.load(open(f'R18/best_{a}_{e}.pkl','rb'))); te,d=R.evaluate('test'); np.savez_compressed(f'R18/t{e}_{a}.npz',test_rank=d['rank'],test_question=d['question']); print(a,e,'%.2f'%(100*te['half_mrr']))
