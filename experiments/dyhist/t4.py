import sys,time;sys.path.insert(0,'work/dyh')
import dy,torch,numpy as np; torch.set_num_threads(2); from dy import *
# 1 fast prior equals theirs
R=make(); k=60; gl=R.glist(R.tr[k-10:k]); t=torch.from_numpy(R.directions(R.tr[k])[0].astype(np.int64)); cfg=[None]
import src.rrgcn as M
c=R.m._history_prior_config() if hasattr(R.m,'_history_prior_config') else None
g=[]; HP.build_history_mask_prob=lambda tr,gg,cf,**kw:(g.append((SLOW_PRIOR(tr,gg,cf),fast_prior(tr,gg,cf))),g[-1][0])[1]
R.m.eval()
with torch.no_grad(): R.score(t.numpy(),k,gl,R.graph(k,t.numpy()),k)
a,b=g[0]; print('prior equal',float((a[0]-b[0])[a[1]].abs().max()),bool((a[1]==b[1]).all())); HP.build_history_mask_prob=fast_prior
# 2 strict: other questions change nothing; released: they do
S=make(arm='strict'); S.m.load_state_dict({k:v for k,v in R.m.state_dict().items() if k in S.m.state_dict()},strict=False); S.m.eval(); f,h=test_fn(S),test_fn(R); tr=t.numpy()
with torch.no_grad():
    A=f(tr,k,gl,0).exp(); B=torch.cat([f(tr[j:j+1],k,gl,0).exp() for j in range(6)]); print('strict: day vs alone',float((A[:6]-B).abs().max()))
    C=h(tr,k,gl,0).exp(); D=torch.cat([h(tr[j:j+1],k,gl,0).exp() for j in range(6)]); print('released: day vs alone',float((C[:6]-D).abs().max()),'typical prob',float(A.max(1).values.mean()))
for X in(R,S):
    X.m.train(); s=time.time(); l=[train_step(X,j) for j in(100,101,102,200,201,202)]; print(X.arm,'losses',np.round(l,2),'%.1fs per day'%((time.time()-s)/6),flush=True)
