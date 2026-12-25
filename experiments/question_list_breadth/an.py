import numpy as np, sys
for d in sys.argv[1:]:
    z=np.fromfile(d+'.out',dtype=np.dtype([('i','i4',4),('m','f4',3)])); I=z['i']; M=100*z['m'].astype(float); fl=I[:,3]; mir=(fl&1)>0; inn=(fl&2)>0; rev=(fl&4)>0; rep=(fl&8)>0
    t=np.unique(I[:,0],return_inverse=True)[1]; n=t.max()+1; J=np.random.default_rng(0).integers(0,n,(4000,n)); c=np.bincount(t,minlength=n); e=M[:,2]-M[:,0]; s=np.bincount(t,e,n); q=np.percentile(s[J].sum(1)/c[J].sum(1),[2.5,97.5])
    print(f"{d:16s} hist {M[:,0].mean():.2f} yest {M[:,1].mean():.2f} day {M[:,2].mean():.2f} gain {e.mean():+.2f} [{q[0]:.2f},{q[1]:.2f}] mirrored {100*mir.mean():.1f}% answer on list of those {100*inn[mir].mean() if mir.any() else 0:.1f}% ; reverse asked {100*rev.mean():.1f}% ; answer already seen (s,r,o) {100*rep.mean():.1f}%, among reverse-asked {100*rep[rev].mean():.1f}%; hist MRR mirrored {M[mir,0].mean() if mir.any() else 0:.1f} -> {M[mir,2].mean() if mir.any() else 0:.1f}")
