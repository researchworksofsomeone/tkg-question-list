# Compares NADEx's forward pass, loss and gradients under real DGL + torch_scatter vs our plain-PyTorch stand-ins.
# Same process setup, same torch build, same seeds; only the graph library differs. Usage: cmp_dgl.py real|shim OUT.npz
import os, sys, numpy as np
mode, out = sys.argv[1], sys.argv[2]
L = "experiments/baselines_and_reference/"
ns = {}
exec(compile(open(L + "lib_fd.py").read() + "\n" + open(L + "lib_nadex.py").read(), "lib", "exec"), ns)
repo = "work/dglcheck/nadex"; src = repo + "/src"
if not os.path.exists(repo + "/.fixed"):
    ns["apply_nadex_fixes"](repo, print); open(repo + "/.fixed", "w").write("1")
if mode == "shim":
    sys.path.insert(0, ns["write_shims"]("work/dglcheck/work_shim"))
sys.path.insert(0, src)
os.chdir(repo)
ns["_prepare_nadex_data"](repo, "ICEWS14", print)
import torch, torch.nn.functional as F
torch.set_num_threads(1)
torch.Tensor.cuda = lambda self, *a, **k: self
_to = torch.Tensor.to
def _to_cpu(self, *a, **k):
    if a and isinstance(a[0], int): a = ("cpu",) + a[1:]
    return _to(self, *a, **k)
torch.Tensor.to = _to_cpu
import dgl, torch_scatter
print(mode, "dgl from", dgl.__file__, "| torch_scatter from", torch_scatter.__file__)
import utils_entity, model_NADEx
from knowledge_graph import _read_triplets_as_list
args = ns["_nadex_args"](src, "ICEWS14", 1, -1, 10, ())
data = utils_entity.load_data("ICEWS14")
tl = utils_entity.split_by_time(data.train); vl = utils_entity.split_by_time(data.valid); sl = utils_entity.split_by_time(data.test)
tt = np.array(sorted(set(data.train[:, 3]))); vt = np.array(sorted(set(data.valid[:, 3]))); st = np.array(sorted(set(data.test[:, 3])))
ht = np.concatenate((tt, vt, st)); nn_, nr = data.num_nodes, data.num_rels
utils_entity.seed_everything(10)
diffu = model_NADEx.create_model_diffu(args)
stt = np.array(_read_triplets_as_list("./data/ICEWS14/e-w-graph.txt", load_time=False))
nsr = len(np.unique(stt[:, 1])); nw = len(np.unique(stt[:, 2])); stt[:, 2] += nn_
g = utils_entity.build_sub_graph(nw + nn_, nsr, stt, False, -1)
model = model_NADEx.Att_Diffuse_model(diffu, args, args.encoder, nn_, nr, dropout=args.dropout, max_time=len(ht),
                                      num_words=nw, num_static_rels=nsr, num_bases=args.n_bases)
model.gpu = "cpu"   # real DGL refuses device index -1; same in both modes
seen = ns["SeenSeq"](tl + vl + sl, ht, nr, args.his_max_len)
allf = np.concatenate([data.train, data.valid, data.test])[:, :4]; inv = allf[:, [2, 1, 0, 3]].copy(); inv[:, 1] += nr
tail = ns["TailHist"](np.concatenate([allf, inv]), nn_, 2 * nr)
def inputs(i):
    o = torch.from_numpy(tl[i]).long(); tr = torch.cat([o, torch.stack([o[:, 2], o[:, 1] + nr, o[:, 0]], 1)])
    seq = torch.from_numpy(seen.get(tt[i], len(tr)) - 1).long()
    h = torch.Tensor(tail.dense((tr[:, 0] * nr * 2 + tr[:, 1]).numpy(), tt[i])); oh = h.masked_fill(h != 0, 1)
    return seq, tr, h, oh, oh.gather(1, tr[:, 2].unsqueeze(-1))
R = {"in_deg": g.in_degrees().numpy(), "edge_norm": g.edata["norm"].numpy().ravel()}
# 1. static RGCN layer alone (eval: rrelu is deterministic)
model.eval()
with torch.no_grad():
    g.ndata["h"] = torch.cat((model.emb_ent, model.words_emb), 0); model.statci_rgcn_layer(g, []); R["static_h"] = g.ndata.pop("h").numpy()
# 2. full forward + scores at one time step (eval)
seq, tr, h, oh, sb = inputs(150)
with torch.no_grad():
    torch.manual_seed(1)
    _, rep, _, _, _, ent, _ = model(seq, tr, False, False, seen_before_label=sb, history_tail_seq=h, static_graph=g)
    R["scores_eval"] = model.diffu_rep_pre([rep], ent, h, oh).numpy()
# 3. three training steps (train mode, the authors' loss), losses and gradients
model.train(); opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
losses = []
for k, i in enumerate((100, 200, 300)):
    seq, tr, h, oh, sb = inputs(i); torch.manual_seed(100 + k)
    sc, rep, w, t, mask, ent, lneg = model(seq, tr, True, False, h, sb, g)
    ld = model.loss_diffu_ce(rep, tr[:, 2], h, oh, tr, mask, ent)
    d = ld - lneg; loss = -(1 - args.lamda) * F.logsigmoid(-args.gamma * d + 1e-8) + ld * args.lamda
    opt.zero_grad(); loss.backward()
    if k == 0:
        R["grad0"] = torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None]).numpy()
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm); opt.step(); losses.append(float(loss))
R["losses"] = np.array(losses)
R["params_after"] = torch.cat([p.detach().reshape(-1) for p in model.parameters()]).numpy()
np.savez(out, **R); print(mode, "losses", losses)
