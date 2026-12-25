import sys;sys.path.insert(0,'work/dyh')
import dy,torch,numpy as np,shutil,os; torch.set_num_threads(1)
c=torch.load('checkpoints/dyhist_icews14_5403.pt',map_location='cpu',weights_only=True)['state_dict']
f=sys.argv[1]; new=np.loadtxt(f,dtype=int); old=np.loadtxt('data/ICEWS14/e-w-graph.txt',dtype=int)
key=lambda a:{(x,r) for x,r,_ in a.tolist()}; print('same entity-relation keys',key(new)==key(old),len(key(new)&key(old)),len(key(old)))
import collections
m={(x,r):w for x,r,w in new.tolist()}; words=np.full(3499,-1); bad=0
for x,r,w in old.tolist():
    if (x,r) in m:
        if words[w] not in (-1,m[x,r]): bad+=1
        words[w]=m[x,r]
print('conflicts',bad,'unset',(words<0).sum(),'perm',len(set(words.tolist())))
R=dy.Run(words=words); have=set(R.m.state_dict()); R.m.load_state_dict({k:v for k,v in c.items() if k in have},strict=False); print(f,dy.show(R.evaluate(days=2)))
