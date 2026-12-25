# every list-model minus history-only pair that our dumps allow, with and without the list
import numpy as np, json, glob, io, contextlib
src=open('experiments/verification/recompute_09.py').read().split("print('=== A recompute')")[0]
exec(src)
def allq(ds):
    a=np.loadtxt(B+ds+'/test.txt',dtype=np.int64)[:,:4]; nr=int(open(B+ds+'/stat.txt').read().split()[1]); return a,nr
def dump(ds,nm,s,ref):
    a,nr=allq(ds); c=a[:,[2,1,0,3]].copy(); c[:,1]+=nr
    O=fix(np.concatenate([np.concatenate([a[a[:,3]==t],c[c[:,3]==t]]) for t in np.unique(a[:,3])])); o=np.lexsort(O.T[::-1])
    z=np.load(D+f"bestofk_audit__arrays__{nm}_{'ICEWS14' if ds=='ICEWS14s' else ds}_seed{s}.npz")['FR'][0].astype(float); assert len(z)==len(O)
    return O[o],100/z[o]
A=glob.glob(L+'live*/*released*npz')
print(len(A)); [print(' ',a[len(L):]) for a in sorted(A)]
R={}
for f in sorted(A):
    n=f[len(L):]
    if 'one' in n.split('/')[1].replace('onedir',''): 
        if '_one_' in n: continue
    g=f.replace('released','strict')
    try: (q,x),(p,y)=ld(f),ld(g)
    except Exception as e: print('skip',n,type(e).__name__); continue
    if len(q)==len(p) and (q==p).all(): R[n.split('__')[-1][:-4]]=(q,x,y)
C={}
C['14','CognTKE s2']=ld(D+'cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz')
C['05','CognTKE s0']=ld(D+'cogntke_0515_seed0__arrays__cogntke_ICEWS05-15_seed0_best.npz')
for k,ds in (('14','ICEWS14s'),('18','ICEWS18')):
    for nm in ('freqdiff','nadex'):
        for s in (1,2,3): C[k,f'{nm} s{s}']=dump(ds,nm,s,None)
for n,(q,x,y) in R.items():
    d={14742:'14',99090:'18',92318:'05'}.get(len(q))
    if d is None: continue
    for (k,c),(p,z) in C.items():
        if k!=d or not (len(p)==len(q)) : continue
        assert (p==q).all(),(n,c)
        print('%-34s %s - %-11s %.2f/%.2f vs %.2f | corr %.2f | with'%(n,d,c,x.mean(),y.mean(),z.mean(),np.corrcoef(y,z)[0,1]),ci(x-z,q[:,3]),'| without',ci(y-z,q[:,3]))
for s in (0,1,2):
    j=json.load(open(D+f'cogntke_seed{s}__results__cogntke_ICEWS14_seed{s}.json')); print(s,{k:v for k,v in j.items() if 'test' in k.lower() or 'mrr' in k.lower()} if isinstance(j,dict) else '')
