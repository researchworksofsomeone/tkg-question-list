import pickle,collections,json,numpy as np,sys
m=pickle.load(open(sys.argv[1],'rb'))[0]
F=["rule1","rep_same","rep_any","log_dt_same","log_dt_any","two_hop","pop_rel","pop_any","name_cell_group","name_cell_role","same_group","same_role","is_self","hist_len","neural","neural_top50","graph","graph_top50"]
d=m.booster_.dump_model()
I=collections.Counter(); M=0.0; nt=collections.Counter()
for t in d['tree_info']:
    r=t['tree_structure']
    if 'split_feature' not in r: continue
    f0=F[r['split_feature']]; N=r['internal_count'] if 'internal_count' in r else None
    L,R=r['left_child'],r['right_child']
    cnt=lambda n: n.get('leaf_count',n.get('internal_count'))
    nL,nR=cnt(L),cnt(R); p=nL/(nL+nR)
    for c,pp in ((L,p),(R,1-p)):
        if 'split_feature' not in c: continue
        f1=F[c['split_feature']]
        if f1==f0: continue
        a,b=c['left_child'],c['right_child']; q=cnt(a)/(cnt(a)+cnt(b))
        iv=pp*(1-pp)*q*(1-q)*(a['leaf_value']-b['leaf_value'])**2
        k=" x ".join(sorted((f0,f1))); I[k]+=iv; nt[k]+=1
tot=sum(I.values())
s=sorted(I.items(),key=lambda x:-x[1]); c=np.cumsum([v for _,v in s])/tot
print('distinct pairs',len(I))
for i,(k,v) in enumerate(s[:10]): print('%2d %-32s trees %3d share %.3f cum %.3f'%(i+1,k,nt[k],v/tot,c[i]))
rk=[k for k,_ in s].index('log_dt_same x rule1')
print('rule x age rank',rk+1,'share %.3f'%(I['log_dt_same x rule1']/tot))
print('pairs for 50/80/90%:',[int(np.searchsorted(c,q))+1 for q in(0.5,0.8,0.9)])
