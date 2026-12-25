"""Released minus strict for any list-model result file, any ICEWS set (run log #179, #183). usage: anaG.py FOLDER"""
import numpy as np,json,os,glob,sys
B='work/nng/work/data/raw/data/'; N8=("Consult","Engage_in_negotiation","Sign_formal_agreement","Discuss_by_telephone","Meet_at_a_'third'_location","Host_a_visit","Make_a_visit","Receive_deployment_of_peacekeepers","Provide_military_protection_or_peacekeeping")
def rel(ds):
    nm=[l.rstrip('\n').split('\t')[0].replace(' ','_') for l in open(B+ds+'/relation2id.txt')]; return [nm.index(x) for x in N8 if x in nm],len(nm)
R={}
for f in sorted(glob.glob(sys.argv[1]+'/*__arrays__*.npz')):
    u=f.split('__arrays__')[1][:-4]; j=json.load(open(f.replace('arrays__','results__')[:-4]+'.json')); z=np.load(f); ds='ICEWS18' if 'i18' in u else 'ICEWS05-15' if 'i0515' in u else 'ICEWS14s'
    S,nr=rel(ds); q=z['test_question']; x=1/z['test_rank']; m=np.isin(q[:,1]%nr,S); R[u]=(q,x,m); s='test_strict_scoring_rank'
    print(u,'best',j['best_epoch'],'of',j['epochs'],'valid %.2f test %.2f | 8: %.2f (%.0f%% of questions) other %.2f'%(100*j['valid'],100*x.mean(),100*x[m].mean(),100*m.mean(),100*x[~m].mean()),'| list removed at test only %.2f'%(100*(1/z[s]).mean()) if s in z.files else '')
for a in R:
    b=a.replace('_released_','_strict_')
    if '_released_' in a and b in R:
        q,x,m=R[a]; assert (q==R[b][0]).all(); d=x-R[b][1]; t=np.unique(q[:,3],return_inverse=True)[1]; n=t.max()+1; I=np.random.default_rng(0).integers(0,n,(4000,n))
        for nm,k in (('all',m|~m),('8',m),('other',~m)):
            s,w=np.bincount(t[k],d[k],n),np.bincount(t[k],minlength=n); c=s[I].sum(1)/w[I].sum(1); print(a,nm,'%+.2f [%.2f, %.2f]'%(100*d[k].mean(),*(100*np.percentile(c,[2.5,97.5]))))
        print('   share in the 8: %.0f%%'%(100*d[m].sum()/d.sum()))
