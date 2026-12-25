import json,numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'text.usetex':True,'text.latex.preamble':r'\usepackage{times}\usepackage{amsmath}','font.family':'serif','font.size':7,'axes.linewidth':0.6})
d=json.load(open('pdp_icews14.json')); P=json.load(open('pairs_top6.json'))['log_dt_any|two_hop']
panels=[('log_dt_same','W3: log age of last repeat','log(1+age)'),('rep_same','W3: repeat count','count'),
        ('log_dt_any','W2: log age, any relation','log(1+age)'),('rule1','W2: temporal rule score','score'),
        ('two_hop','W1: two-hop paths','paths'),('pop_rel','W0: relation popularity (7 steps)','count'),
        ('graph','W0: graph forecaster','score'),('name_cell_group','names: group answer count','count')]
fig=plt.figure(figsize=(6.75,2.55))
gs=fig.add_gridspec(2,5,width_ratios=[1,1,1,1,1.25],wspace=0.42,hspace=0.75,left=0.07,right=0.935,top=0.9,bottom=0.15)
col={'W3':'#1f5aa6','W2':'#2a9d8f','W1':'#e9a23b','W0':'#9b5de5','na':'#7a7a7a'}
allmax=max(max(np.abs(d['curves'][k][1])) for k,_,_ in panels)
for n,(k,title,xl) in enumerate(panels):
    ax=fig.add_subplot(gs[n//4,n%4]); x,y=map(np.array,d['curves'][k])
    if k in ('rep_same','two_hop','pop_rel','name_cell_group','rule1','graph'): m=x>=0; x,y=x[m],y[m]
    c=col.get(title[:2],col['na'])
    ax.step(x,y,where='post',color=c,lw=1.1)
    if k in ('rep_same','two_hop','pop_rel','name_cell_group'): ax.set_xscale('symlog',linthresh=1)
    ax.set_title(title,fontsize=6.6,pad=2); ax.set_xlabel(xl,fontsize=6,labelpad=1)
    ax.set_ylim(-allmax*0.75,allmax*0.75) if False else None
    ax.axhline(0,color='0.8',lw=0.4,zorder=0); ax.tick_params(labelsize=5.5,length=2,pad=1)
    if n%4==0: ax.set_ylabel('effect on score',fontsize=6)
ax=fig.add_subplot(gs[:,4]); ga,gb,I=np.array(P['ga']),np.array(P['gb']),np.array(P['I'])
v=np.abs(I).max()
im=ax.pcolormesh(np.arange(len(gb)+1),np.arange(len(ga)+1),I,cmap='RdBu_r',vmin=-v,vmax=v,shading='flat')
yt=[0,len(ga)//2,len(ga)-1]; ax.set_yticks(np.array(yt)+0.5); ax.set_yticklabels([f'{abs(ga[i]):.1f}' for i in yt])
xt=[0,len(gb)//2,len(gb)-1]; ax.set_xticks(np.array(xt)+0.5); ax.set_xticklabels([f'{max(gb[i],0):.0f}' for i in xt])
ax.set_xlabel('W1 two-hop paths',fontsize=6,labelpad=1); ax.set_ylabel('W2 log(1+age), any relation',fontsize=6,labelpad=1)
ax.set_title('strongest pair: age $\\times$ two-hop',fontsize=6.6,pad=2); ax.tick_params(labelsize=5.5,length=2,pad=1)
cb=fig.colorbar(im,ax=ax,fraction=0.06,pad=0.03); cb.ax.tick_params(labelsize=5); cb.set_label('score',fontsize=5.5,labelpad=1)
fig.savefig('onepage_icews14.pdf'); fig.savefig('onepage_icews14.png',dpi=160)
