"""DyHist (github.com/PANPANKK/DyHist, 614650d) on CPU. Authors' model, layers, decoder, graph builders and command line; added here:
in-memory inputs, ties counted half, per-question ranks, and the arm in which a question sees only itself."""
import os,sys,argparse,shlex,re,time,random
import numpy as np, torch, torch.nn.functional as F
REPO=os.path.abspath('work/dyh/repo'); SHIM=os.path.abspath('work/lst/N3/w/shims_tirgn')
sys.path[:0]=[SHIM,REPO,os.path.abspath('experiments/question_list')]
torch.Tensor.cuda=lambda s,*a,**k:s; torch.nn.Module.cuda=lambda s,*a,**k:s
os.chdir(REPO)
import dgl
dgl.DGLGraph.edges=lambda g,form='uv',order=None:(g._src,g._dst)   # DGL returns edges in insertion order
dgl.DGLGraph.num_edges=lambda g:len(g._src)
from rgcn import utils as U
from rgcn.knowledge_graph import _read_triplets_as_list
from src.rrgcn import RecurrentRGCN
import lib_logcl as LL
SRC=open('src/main.py',encoding='utf-8').read()
def get_args(ds,extra=()):
    i=SRC.index("    parser = argparse.ArgumentParser("); j=SRC.index("    args = parser.parse_args()"); ns={'argparse':argparse}
    exec(compile("\n".join(l[4:] for l in SRC[i:j].splitlines()),'p','exec'),ns)
    cfg=re.sub(r'#.*','',open('configs/dyhist_icews14_5403.sh').read()); cfg=[w for w in shlex.split(cfg.replace('COMMON_ARGS=(','').replace('METHOD_ARGS=(','').replace(')','')) if w!='--query-time-emb']   # their parser has no such flag; its default is on
    return ns['parser'].parse_args(['-d',ds,'--gpu','0','--seed','3407','--lr','0.001','--n-epochs','80','--early-stop-patience','8','--evaluate-every','1']+cfg+list(extra))
class Run:
    def __init__(s,ds='ICEWS14',seed=3407,arm='released',words=None):
        a=s.a=get_args(ds); a.gpu='cpu'; s.arm=arm; d=U.load_data(ds)
        s.tr,s.va,s.te=(U.split_by_time(x) for x in(d.train,d.valid,d.test)); s.NE,s.NR=d.num_nodes,d.num_rels
        ff=lambda k:f'data/{ds}/{k}_filter.txt'
        s.ans={k:U.load_all_answers_for_time_filter(np.loadtxt(ff(k),dtype=np.int64) if os.path.exists(ff(k)) else x,s.NR,s.NE,False) for k,x in(('valid',d.valid),('test',d.test))}
        st=np.array(_read_triplets_as_list(f'./data/{ds}/e-w-graph.txt',{},{},load_time=False)); nsr,nw=len(np.unique(st[:,1])),len(np.unique(st[:,2]))
        if words is not None: st[:,2]=words[st[:,2]]
        st[:,2]+=s.NE; random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        i=SRC.index("    model = RecurrentRGCN("); j=SRC.index("    if use_cuda:\n        torch.cuda.set_device",i)
        ns=dict(RecurrentRGCN=RecurrentRGCN,args=a,num_nodes=s.NE,num_rels=s.NR,num_static_rels=nsr,num_words=nw,use_cuda=True,train_list=s.tr,valid_list=s.va,test_list=s.te)
        exec(compile("\n".join(l[4:] if l.startswith('    ') else l for l in SRC[i:j].splitlines()),'m','exec'),ns); s.m=ns['model']
        s.static=U.build_sub_graph(nw+s.NE,nsr,st,True,a.gpu); s.opt=torch.optim.Adam(s.m.parameters(),lr=a.lr,weight_decay=1e-5)
        s.all=s.tr+s.va+s.te; s.past=LL.PastFacts(s.tr+s.va,s.NE,s.NR); s.trainsr=LL.PastFacts(s.tr,s.NE,s.NR)
    directions=LL.LogCLRun.directions
    def pairs(s,trip):
        d={}
        for x,r in trip[:,:2].tolist(): d.setdefault(x,set()).add(r)
        ent=sorted(d);idx,span,n=[],[],0
        for e in ent: span.append((n,n+len(d[e])));idx.extend(d[e]);n+=len(d[e])
        return [torch.as_tensor(np.array(x)).long() for x in(ent,span,idx)]
    def glist(s,sn): return [U.build_sub_graph(s.NE,s.NR,g,True,'cpu') for g in sn]
    def graph(s,k,trip,kd=None,full=False):
        """their sampler: facts before step k with a source that is asked about or is an answer, in steps before kd, to an asked (s, r)"""
        a=s.past.before(k)
        if not full:
            b=(s.trainsr if kd is not None else s.past).before(kd or k); R2=2*s.NR; sr=np.unique(trip[:,0].astype(np.int64)*R2+trip[:,1])
            two=b[np.isin(b[:,0]*R2+b[:,1],sr),2]; a=a[np.isin(a[:,0],np.union1d(two,trip[:,0]))]
        return U.build_graph(s.NE,s.NR,a,True,'cpu')
    def score(s,trip,k,gl,g,ti): return s.m.predict(s.pairs(trip),g,ti,gl,s.NR,s.static,torch.from_numpy(trip).long(),True)[1]
    def rank(s,sc,trip,ans):
        sc=sc.double().clone(); t=torch.from_numpy(trip); true=sc.gather(1,t[:,2:3])
        ij=[(j,x) for j,(h,r,o) in enumerate(trip.tolist()) for x in ans[h][r] if x!=o]
        if ij: ij=torch.as_tensor(ij); sc[ij[:,0],ij[:,1]]=-float('inf')
        return (1+(sc>true).sum(1)+((sc==true).sum(1)-1)/2).numpy()
    def evaluate(s,split='test',days=None,fn=None):
        ev,b=(s.va,len(s.tr)) if split=='valid' else (s.te,len(s.tr)+len(s.va)); s.m.eval(); out=[]
        with torch.no_grad():
            for ti,x in enumerate(ev[:days]):
                gl=s.glist(s.all[b+ti-s.a.test_history_len:b+ti])
                for di,trip in enumerate(s.directions(x)):
                    trip=trip.astype(np.int64)
                    sc=(fn or s.released)(trip,b,gl,ti); out.append(np.c_[trip,np.full(len(trip),ti),np.full(len(trip),di),s.rank(sc,trip,s.ans[split][ti])])
        return np.concatenate(out)
    def released(s,trip,b,gl,ti): return s.score(trip,b,gl,s.graph(b,trip,kd=len(s.tr)),b+ti)
def show(o): r=1/o[:,5]; return 'object %.2f subject %.2f both %.2f'%tuple(100*x for x in(r[o[:,4]==0].mean(),r[o[:,4]==1].mean(),r.mean()))

# ---- the question sees only itself -------------------------------------------------------------------------------------------
def fast_prior(triples,g_list,cfg,**k):
    """Same counts as their build_history_mask_prob for the released setting, without the Python loop over questions."""
    import math
    if not(cfg.history_mask_mode=='dynamic-frequency' and cfg.history_mask_alpha>0 and cfg.history_prior_topk<=0 and not cfg.history_surge_recent_only): raise RuntimeError('fast_prior: other setting')
    if not g_list: return None
    Q=len(triples); key=triples[:,0]*(2*cfg.num_rels)+triples[:,1]; uk,back=torch.unique(key,return_inverse=True)
    dec,rec,lon=(torch.zeros(len(uk),cfg.num_ents) for _ in range(3)); rw=min(cfg.history_dynamic_window,len(g_list)); lw=max(1,len(g_list)-rw)
    for i,g in enumerate(g_list):
        s,d=g.edges(order='eid'); e=s*(2*cfg.num_rels)+g.edata['type']; j=torch.searchsorted(uk,e).clamp(max=len(uk)-1); ok=uk[j]==e; j,d=j[ok],d[ok]; lag=max(1,len(g_list)-i); one=torch.ones(len(j))
        dec.index_put_((j,d),one*math.exp(-cfg.history_mask_decay*lag),accumulate=True); (rec if lag<=rw else lon).index_put_((j,d),one,accumulate=True)
    h=(torch.log1p(dec)+cfg.history_dynamic_trend_weight*torch.relu(rec/float(rw)-lon/float(lw)))[back]; den=h.sum(1,keepdim=True); valid=den.squeeze(1)>0
    if not valid.any(): return None
    return h/den.clamp_min(1e-12),valid
import src.modules.history_prior as HP
SLOW_PRIOR=HP.build_history_mask_prob; HP.build_history_mask_prob=fast_prior
class Strict:
    """Patches one model. Candidates get the zero gate their code gives to an entity that is not asked about; the subject row of each question is
    recomputed with the gate of its own (subject, relation). Three pooled inputs (snapshot scores, window policy bank) get a fixed list instead of
    the day's: every entity asked about with the mean relation, and every relation once."""
    def __init__(z,m,NE,NR):
        z.m,z.NE,z.NR=m,NE,NR; o={k:getattr(m,k) for k in('forward','_apply_rhs_screen','_descriptor_query_mask','_set_query_relation_context','_build_local_history_summary','_semantic_window_reorder','_apply_fast_slow_fusion')}; z.o=o; z.dec=m.decoder_ob.forward
        m.forward=z.forward; m._apply_rhs_screen=z.rhs; m._descriptor_query_mask=lambda q:z.fixed; m._set_query_relation_context=lambda r:o['_set_query_relation_context'](m.emb_rel)
        m._build_local_history_summary=z.summary; m._semantic_window_reorder=z.reorder; m._apply_fast_slow_fusion=lambda h,hs:o['_apply_fast_slow_fusion'](h,[torch.cat([x,x[z.us]]) for x in hs]); m.decoder_ob.forward=z.decode
    def set(z,trip):
        uq,z.back=torch.unique(trip[:,0]*2*z.NR+trip[:,1],return_inverse=True); z.us,z.ur=torch.div(uq,2*z.NR,rounding_mode='floor'),uq%(2*z.NR)
    def rhs(z,his,q): z.raw=his; return z.o['_apply_rhs_screen'](his,q)
    def forward(z,g,t,q,gl,st,cuda):
        m=z.m; base=m._current_query_entity_emb(t); z.own=m._build_query_embedding(base[z.us],m.emb_rel[z.ur]); z.fixed=m._build_query_embedding(base,m.emb_rel.mean(0,keepdim=True).expand(z.NE,-1)); z.seen=[]
        hk=m.w2.register_forward_pre_hook(lambda mod,i:z.seen.append(i[0]))
        try: h,s,r,his,hr,a,b=z.o['forward'](g,t,torch.zeros_like(q),gl,st,cuda)
        finally: hk.remove()
        x=z.o['_apply_rhs_screen'](z.raw[z.us],z.own); x=F.normalize(F.softmax(m.w5(z.own+x),1)*x); return h,s,r,torch.cat([his,x]),hr,a,b
    def summary(z,att,sc,hs):
        cur=z.seen; assert len(cur)==len(att)==len(hs)
        own=[F.softmax(z.m.w2(z.own+c[z.us]),1)*h[z.us] for c,h in zip(cur[:len(hs)],hs)]
        return z.o['_build_local_history_summary']([torch.cat([a[0],b]).unsqueeze(0) for a,b in zip(att,own)],sc,[torch.cat([h,h[z.us]]) for h in hs])
    def reorder(z,att,sc,hs):
        i,s,_=z.o['_semantic_window_reorder'](list(range(len(att))),sc,[h[:z.NE] for h in hs]); return [att[j] for j in i],s,[hs[j] for j in i]
    def decode(z,emb,rel,trip,his,*a,**k):
        t=trip.clone(); t[:,0]=z.NE+z.back; x,c=z.dec(emb,rel,t,his,*a,**k); return x[:,:z.NE],c
def make(ds='ICEWS14',seed=3407,arm='released'):
    R=Run(ds,seed,arm); R.z=Strict(R.m,R.NE,R.NR) if arm=='strict' else None; return R
def train_step(R,k):
    """main.py: one update per day on the sum of the two directions"""
    gl=R.glist(R.tr[max(0,k-R.a.train_history_len):k]); L=0
    for trip in R.directions(R.tr[k]):
        trip=trip.astype(np.int64); t=torch.from_numpy(trip)
        if R.z: R.z.set(t)
        e,_,s,c=R.m.get_loss(R.pairs(trip),R.graph(k,trip,full=R.arm=='strict'),k,gl,t,R.static,True); L=L+e+s+c
    R.opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(R.m.parameters(),R.a.grad_norm); R.opt.step(); return float(L)
def test_fn(R):
    def f(trip,b,gl,ti):
        if R.arm=='released': return R.released(trip,b,gl,ti)
        R.z.set(torch.from_numpy(trip)); return R.score(trip,b,gl,R.graph(b,trip,full=True),b+ti)
    return f
