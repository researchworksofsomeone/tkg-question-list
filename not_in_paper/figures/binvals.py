import sys,json; sys.path.insert(0,'work/figs')
from pdp_core import *
FE=["rule1","rep_same","rep_any","log_dt_same","log_dt_any","two_hop","pop_rel","pop_any","name_cell_group","name_cell_role","same_group","same_role","is_self","hist_len","neural","neural_top50","graph","graph_top50"]
out={}
for i in [10,11,12,15,17]:
    v0,v1=F({i:0.0}),F({i:1.0}); out[FE[i]]=[v0,v1]
json.dump(out,open('binvals.json','w')); print(out)
