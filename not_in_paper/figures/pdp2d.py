import sys; sys.path.insert(0,'work/figs')
from pdp_core import *
import json
def grid(i,n=None):
    ts=np.unique(thr[i]); lo,hi=ts.min(),ts.max(); span=hi-lo if hi>lo else 1
    return np.unique(np.concatenate([ts+1e-9,[lo-1e-9, hi+0.05*span]]))
a,b=0,3  # rule1 x log_dt_same
ga,gb=grid(a),grid(b)
Z=np.array([[F({a:x,b:y}) for y in gb] for x in ga])
# pure interaction: subtract main effects
ma=np.array([F({a:x}) for x in ga]); mb=np.array([F({b:y}) for y in gb]); c=F({})
I=Z-ma[:,None]-mb[None,:]+c
json.dump({'ga':ga.tolist(),'gb':gb.tolist(),'Z':Z.tolist(),'I':I.tolist()},open('pair_rule_dt.json','w'))
print(np.abs(I).max(), Z.max()-Z.min())
