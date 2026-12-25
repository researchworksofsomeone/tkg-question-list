# bytes kept for the backward pass (unique storages), device independent; H = history days
import sys,torch,time,collections,traceback; torch.set_num_threads(2); torch.Tensor.cuda=lambda s,*a,**k:s; Q='experiments/'
exec(compile(open(Q+'question_list/lib_logcl.py').read()+'\n'+open(Q+'dyhist/lib_dyhist.py').read(),'ev','exec'),globals())
arm,k=sys.argv[1],int(sys.argv[2]); R=DyHistRun('work/dyh/repo','work/lst/N3/w/shims_tirgn','ICEWS14',0,'cpu',arm,print); R.model.train()
par={p.untyped_storage()._cdata for p in R.model.parameters()}
for H in [int(x) for x in sys.argv[3].split(',')]:
    seen={}; where=collections.Counter()
    def pack(x):
        s=x.untyped_storage(); 
        if s._cdata not in par and s._cdata not in seen:
            seen[s._cdata]=s.nbytes()
            f=[q for q in traceback.extract_stack(limit=14) if '/repo/' in q.filename or q.filename=='ev']; where[(f[-1].filename.split('/')[-1],f[-1].lineno,f[-1].name) if f else '?']+=s.nbytes()
        return x
    trip=R.directions(R.train[k])[0]; gl=R.glist(R.train[k-H:k]); t=torch.from_numpy(trip); tt=time.time()
    if R.z: R.z.set(t)
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x): o=R.model.get_loss(R.pairs(trip),R.graph(k,trip),k,gl,t,R.static,True)
    print(arm,'day',k,'rows',len(trip),'H',H,'saved %.2f GB one direction'%(sum(seen.values())/1e9),'%.0fs'%(time.time()-tt),flush=True)
    if H==int(sys.argv[3].split(',')[-1]): [print(arm,'   %.2f GB'%(b/1e9),w) for w,b in where.most_common(7)]
    del o
