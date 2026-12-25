import json,numpy as np, matplotlib
def fm(v):
    return '0' if abs(v)<1e-3 else (f'{v:.0f}' if abs(v)>=10 else f'{v:.2g}')
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'text.usetex':True,'text.latex.preamble':r'\usepackage{times}','font.family':'serif','font.size':7})
P=json.load(open('pairs_top6.json')); S=json.load(open('pair_shares.json'))
lab={'log_dt_any':'W2 log(1+age), any rel.','two_hop':'W1 two-hop paths','graph':'graph forecaster','rule1':'W2 rule score',
 'name_cell_role':'names: role count','same_group':'same name group','name_cell_group':'names: group count','is_self':'candidate $=s$','neural':'ComplEx score'}
fig,axs=plt.subplots(2,3,figsize=(6.6,4.0)); plt.subplots_adjust(wspace=0.55,hspace=0.6,left=0.09,right=0.95,top=0.92,bottom=0.1)
for ax,(k,d) in zip(axs.flat,P.items()):
    a,b=k.split('|'); ga,gb,I=np.array(d['ga']),np.array(d['gb']),np.array(d['I']); v=np.abs(I).max()
    im=ax.pcolormesh(np.arange(len(gb)+1),np.arange(len(ga)+1),I,cmap='RdBu_r',vmin=-v,vmax=v)
    yt=sorted(set([0,len(ga)//2,len(ga)-1])); ax.set_yticks(np.array(yt)+0.5); ax.set_yticklabels([fm(ga[i]) for i in yt])
    xt=sorted(set([0,len(gb)//2,len(gb)-1])); ax.set_xticks(np.array(xt)+0.5); ax.set_xticklabels([fm(gb[i]) for i in xt])
    ax.set_ylabel(lab[a],fontsize=6.5); ax.set_xlabel(lab[b],fontsize=6.5); ax.tick_params(labelsize=5.5)
    key=' x '.join(sorted((a,b))); ax.set_title(f'share {100*S[key]:.1f}\\%',fontsize=7)
    fig.colorbar(im,ax=ax,fraction=0.05,pad=0.03).ax.tick_params(labelsize=5)
fig.savefig('pairs_top6.pdf')
