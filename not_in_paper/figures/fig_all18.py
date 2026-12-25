import json,numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'text.usetex':True,'text.latex.preamble':r'\usepackage{times}\usepackage{amsmath}','font.family':'serif','font.size':7,'axes.linewidth':0.6})
d=json.load(open('pdp_icews14.json')); B=json.load(open('binvals.json'))
FE=["rule1","rep_same","rep_any","log_dt_same","log_dt_any","two_hop","pop_rel","pop_any","name_cell_group","name_cell_role","same_group","same_role","is_self","hist_len","neural","neural_top50","graph","graph_top50"]
fig,axs=plt.subplots(3,6,figsize=(6.75,3.6)); 
for ax,k in zip(axs.flat,FE):
    if k not in d['curves'] or d['thr'][k][2]<=1 and k not in d['curves']:
        ax.text(0.5,0.5,'not used',ha='center',va='center',fontsize=6); ax.set_title(k.replace('_',r'\_'),fontsize=6.5); ax.set_xticks([]); ax.set_yticks([]); continue
    if k in B:
        v0,v1=B[k]; m=(v0+v1)/2; ax.bar([0,1],[v0-m,v1-m],width=0.5,color='#1f5aa6'); ax.set_xticks([0,1]); ax.set_xticklabels(['0','1'])
        ax.set_title(k.replace('_',r'\_'),fontsize=6.5,pad=2); ax.tick_params(labelsize=5,length=2,pad=1); ax.axhline(0,color='0.6',lw=0.4); continue
    x,y=map(np.array,d['curves'][k])
    if k not in ('neural','log_dt_any'): m=x>=0; x,y=x[m],y[m]
    ax.step(x,y,where='post',lw=1,color='#1f5aa6')
    if k in ('rep_same','rep_any','two_hop','pop_rel','pop_any','name_cell_group','name_cell_role','hist_len'): ax.set_xscale('symlog',linthresh=1)
    ax.set_title(k.replace('_',r'\_'),fontsize=6.5,pad=2); ax.tick_params(labelsize=5,length=2,pad=1); ax.axhline(0,color='0.85',lw=0.4,zorder=0)
fig.tight_layout(pad=0.3,h_pad=0.6,w_pad=0.4); fig.savefig('all18_icews14.pdf'); fig.savefig('all18_icews14.png',dpi=150)
print({k:d['thr'].get(k) for k in FE if k not in d['curves']})
