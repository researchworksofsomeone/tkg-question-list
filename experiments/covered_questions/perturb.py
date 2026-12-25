import sys,os,json,shutil,numpy as np,types
E="experiments/"
sh="work/chk/shims"
if not os.path.exists(sh): shutil.copytree(E+"shims",sh)
import torch; torch.Tensor.cuda=lambda s,*a,**k:s; torch.nn.Module.cuda=lambda s,*a,**k:s
torch.set_num_threads(2)
sys.path.insert(0,E+"question_list"); import lib_lists as LL, lib_logcl as LC
LL.write_list_shims(sh); LC.write_logcl_shims(sh); LL.write_list_shims(sh)
D="work/code/adlnlp_re-temp/data/ICEWS14"
kind=sys.argv[1]; rng=np.random.default_rng(0); log=print
def other(f,k,NE,NR):
    """same rows count, first k questions identical, all others replaced by random questions"""
    g=f.copy(); n=len(f)-k; g[k:,0]=rng.integers(0,NE,n); g[k:,1]=rng.integers(0,NR,n); g[k:,2]=rng.integers(0,NE,n); return g
def diff(a,b): return "max log-prob change %.2e, top answer changed for %.0f%%"%((a.log_softmax(1)-b.log_softmax(1)).abs().max().item(),100*(a.argmax(1)!=b.argmax(1)).float().mean().item())
if kind in("retemp","dimnet"):
    os.environ["LCL_TEST_DAYS"]="14"
    repo={"retemp":"work/code/adlnlp_re-temp","dimnet":"work/code/hhdo_DiMNet"}[kind]
    R=LL.LIST_MODELS[kind](repo,sh,D,0,"cpu","released"); R.model.eval()
    i=R.n[0]+R.n[1]; f=R.days[i].copy(); k=20; g=other(f,k,R.NE,R.NR)
    def sc(x,arm="released"):
        R.days[i]=x
        if kind=="retemp": R.err[i]=[R.m["utils"].get_entity_related_relation(y,R.NE,R.NR) for y in (x,R.inv(x))]
        with torch.no_grad(): return R.scores(i,arm)[0][:k]
    a=sc(f); print(kind,"rows",len(f),"focal",k,"| repeat run",diff(a,sc(f)),"| other questions replaced: max prob change, share of top-1 changed",diff(a,sc(g)))
    print("   control arm without the list:",diff(sc(f,"strict"),sc(g,"strict")))
else:
    os.environ["LCL_TEST_DAYS"]="10"
    repo="work/chk/LogCL"
    if not os.path.exists(repo+"/data"):
        shutil.copytree("work/code/WeiChen3690_LogCL",repo,dirs_exist_ok=True); shutil.unpack_archive(repo+"/data.zip",repo)
        import subprocess; subprocess.run([sys.executable,"ent2word.py"],cwd=repo+"/data/ICEWS14",check=True,stdout=subprocess.DEVNULL,env=dict(os.environ,PYTHONHASHSEED="0"))
    R=LC.LogCLRun(repo,sh,"ICEWS14",0,"cpu","released",log); R.model.eval()
    k0=len(R.train); f=R.test[0][:,:3].copy(); k=20; g=other(f,k,R.NE,R.NR); gl=R.glist((R.train+R.valid)[-7:])
    def sc(x,arm="released"):
        fw,iv=R.directions(x); G=R.graph(k0,fw,fw[:,0],arm); t=torch.from_numpy(fw.copy()).long()
        with torch.no_grad():
            return (R.model.predict(R.pairs(fw),G,0,gl,R.NR,R.static,t,True)[1] if arm=="released" else R.strict_scores(t,G,0,gl,False))[:k]
    a=sc(f); print("logcl rows",len(f),"focal",k,"| repeat run",diff(a,sc(f)),"| other questions replaced",diff(a,sc(g)))
    print("   control arm without the list:",diff(sc(f,"strict"),sc(g,"strict")))
