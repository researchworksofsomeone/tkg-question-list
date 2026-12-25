import torch,numpy as np,glob,os
from scipy.stats import spearmanr
c=torch.load('work/dyh/repo/checkpoints/dyhist_icews14_5403.pt',map_location='cpu',weights_only=True)['state_dict']
E=c['dynamic_emb'].numpy(); W=c['words_emb'].numpy(); Rl=c['emb_rel'].numpy(); b=c['decoder_ob.b'].numpy(); print('norms',np.linalg.norm(E,axis=1)[:5],'bias sd',b.std(),'words',np.linalg.norm(W,axis=1).min(),np.linalg.norm(W,axis=1).max())
n=np.linalg.norm(E,axis=1); nr=np.linalg.norm(Rl,axis=1); nh=c['history_rel_strength.weight'].numpy()[:,0]
for d in ('work/dyh/repo/data/ICEWS14','/tmp/tirgn/data/ICEWS14s','/tmp/tirgn/data/ICEWS14','/tmp/ext2/clones/CGCL-codes_RETIA/data/ICEWS14','/tmp/fd/data/ICEWS14','/tmp/fdc/data/i14'):
    f=d+'/train.txt'
    if not os.path.exists(f): print(d,'no train'); continue
    x=np.loadtxt(f,dtype=int,usecols=(0,1,2,3)); st=open(d+'/stat.txt').read().split()[:2] if os.path.exists(d+'/stat.txt') else '?'
    fo=np.bincount(np.r_[x[:,0],x[:,2]],minlength=7128)[:7128]; fr=np.bincount(np.r_[x[:,1],x[:,1]+230],minlength=460)[:460]
    print(d,len(x),st,'entity: norm~freq %.3f bias~freq %.3f | relation norm~freq %.3f strength~freq %.3f'%(spearmanr(n,fo)[0],spearmanr(b,fo)[0],spearmanr(nr,fr)[0],spearmanr(np.abs(nh),fr)[0]))
    ew=d+'/e-w-graph.txt'
    if os.path.exists(ew):
        w=np.loadtxt(ew,dtype=int); wf=np.bincount(w[:,2],fo[np.minimum(w[:,0],7127)],minlength=3499)[:3499]; print('    words norm~freq %.3f'%spearmanr(np.linalg.norm(W,axis=1),wf)[0])
