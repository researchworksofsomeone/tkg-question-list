import sys; sys.path.insert(0,'work/figs')
from pdp_core import *
import json
def grid(i):
    ts=np.unique(thr[i]); lo,hi=ts.min(),ts.max(); span=hi-lo if hi>lo else 1
    return np.unique(np.concatenate([ts+1e-9,[lo-1e-9, hi+0.05*span]]))
pairs=[('log_dt_any','two_hop'),('graph','rule1'),('name_cell_role','same_group'),('graph','name_cell_group'),('is_self','two_hop'),('log_dt_any','neural')]
out={}
c=F({})
for a_,b_ in pairs:
    a,b=FE.index(a_),FE.index(b_)
    ga,gb=grid(a),grid(b)
    if len(ga)>40: ga=ga[np.linspace(0,len(ga)-1,40).astype(int)]
    if len(gb)>40: gb=gb[np.linspace(0,len(gb)-1,40).astype(int)]
    Z=np.array([[F({a:x,b:y}) for y in gb] for x in ga])
    ma=np.array([F({a:x}) for x in ga]); mb=np.array([F({b:y}) for y in gb])
    I=Z-ma[:,None]-mb[None,:]+c
    out[f'{a_}|{b_}']={'ga':ga.tolist(),'gb':gb.tolist(),'I':I.tolist()}
    print(a_,b_,len(ga),len(gb),np.abs(I).max())
json.dump(out,open('pairs_top6.json','w'))
