import sys,torch,time,numpy as np; torch.set_num_threads(2); torch.Tensor.cuda=lambda s,*a,**k:s; Q='experiments/'
exec(compile(open(Q+'question_list/lib_logcl.py').read()+'\n'+open(Q+'dyhist/lib_dyhist.py').read(),'ev','exec'),globals())
def g(k): return int([l for l in open('/proc/self/status') if l.startswith(k)][0].split()[1])/1e6
arm=sys.argv[1]; R=DyHistRun('work/dyh/repo','work/lst/N3/w/shims_tirgn','ICEWS14',0,'cpu',arm,print)
n=np.array([len(s) for s in R.train]); print(arm,'days',len(n),'median',int(np.median(n)),'max',n.max(),'at',n.argmax(),'last10',n[-10:],'test max',max(len(s) for s in R.test),'params M',sum(p.numel() for p in R.model.parameters())/1e6,flush=True)
R.model.train()
for k in [int(x) for x in sys.argv[2].split(',')]:
    open('/proc/self/clear_refs','w').write('5'); b=g('VmRSS'); t=time.time(); l=R.train_step(k); print(arm,'day',k,'rows',n[k],'base %.2f peak %.2f add %.2f GB'%(b,g('VmHWM'),g('VmHWM')-b),'%.0fs loss %.2f'%(time.time()-t,l),flush=True)
