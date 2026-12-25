import re,numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'text.usetex':True,'text.latex.preamble':r'\usepackage{times}\usepackage{amsmath}','font.family':'serif','font.size':7,'axes.linewidth':0.6})
md=open('experiments/ablation/ABLATION_4SEED.md').read()
R={}
for l in md.splitlines():
    if l.startswith('| ') and '[' in l:
        c=[x.strip() for x in l.strip('|').split('|')]
        R[c[0]]=[(float(re.match(r'([+-]?[\d.]+)',x).group(1)),float(re.search(r'\[([\d.]+)\]',x).group(1))) for x in c[1:]]
ds=['ICEWS14','ICEWS18','ICEWS05-15','GDELT','YAGO','WIKI']
arms=[('gam_400x2','additive (400 stumps)','#c44e52','o'),('tiny_100x4','100 trees, depth 2','#8172b2','s'),('ga2m_400xd2','GA$^2$M (400 trees, depth 2)','#1f5aa6','D'),('no_neural','full minus neural cells','#55a868','^')]
fig,ax=plt.subplots(figsize=(3.25,1.9)); ax.axhline(0,color='0.5',lw=0.6)
for j,(a,lab,c,mk) in enumerate(arms):
    x=np.arange(6)+(j-1.5)*0.17; y=[R[a][i][0] for i in range(6)]; e=[R[a][i][1] for i in range(6)]
    ax.errorbar(x,y,yerr=e,fmt=mk,ms=3.2,color=c,lw=0.8,capsize=1.5,label=lab)
ax.set_xticks(range(6)); ax.set_xticklabels(['I14','I18','I05-15','GDELT','YAGO','WIKI'],fontsize=6.5)
ax.set_ylabel('$\\Delta$ test MRR vs. full ranker',fontsize=6.5); ax.tick_params(labelsize=6,length=2)
ax.legend(fontsize=5.6,frameon=False,loc='lower right',ncol=1,handletextpad=0.3,borderaxespad=0.2)
ax.set_ylim(-2.1,0.35); fig.tight_layout(pad=0.3)
fig.savefig('capacity.pdf'); fig.savefig('capacity.png',dpi=200)
