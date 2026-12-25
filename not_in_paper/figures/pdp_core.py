import pickle, numpy as np, json
FE=["rule1","rep_same","rep_any","log_dt_same","log_dt_any","two_hop","pop_rel","pop_any","name_cell_group","name_cell_role","same_group","same_role","is_self","hist_len","neural","neural_top50","graph","graph_top50"]
m=pickle.load(open('work/hfwork/dl/closure_ablation/ckpt/ICEWS14_seed0_6060d28d/arbiter_ga2m_400xd2.pkl','rb'))[0]
dump=m.booster_.dump_model()
trees=[t['tree_structure'] for t in dump['tree_info']]
def pd(node, vals):  # vals: dict feat->value ; Friedman weighted recursion
    if 'leaf_value' in node: return node['leaf_value']
    f=node['split_feature']; 
    L,R=node['left_child'],node['right_child']
    if f in vals:
        v=vals[f]; thr=node['threshold']
        dt=node.get('decision_type','<=')
        go_left = (v<=thr) if dt=='<=' else (v==thr)
        if np.isnan(v): go_left=node.get('default_left',True)
        return pd(L if go_left else R, vals)
    cl=L.get('internal_count',L.get('leaf_count')); cr=R.get('internal_count',R.get('leaf_count'))
    return (cl*pd(L,vals)+cr*pd(R,vals))/(cl+cr)
def F(vals): return sum(pd(t,vals) for t in trees)
# thresholds per feature
thr={}
def walk(n):
    if 'leaf_value' in n: return
    thr.setdefault(n['split_feature'],[]).append(n['threshold']); walk(n['left_child']); walk(n['right_child'])
for t in trees: walk(t)
