# ------------------------------------------------------------------------------------ Re-Temp and DiMNet as cells
# Two more published models that read the day's question list, run with their own code at pinned commits:
#   Re-Temp (EMNLP Findings 2023, github.com/adlnlp/re-temp): every entity is gated by the mean of the relations it is
#     asked about on the day being forecast (their err_mat).
#   DiMNet (ACL Findings 2025, github.com/hhdo/DiMNet): the model answers all of the day's questions in both directions,
#     adds the top answers as a virtual graph, passes messages over it once and answers again.
# Arms:
#   released : their model code and inputs unchanged.
#   strict   : the same model, loss, schedule and stopping rule, but the list of the day being forecast is replaced by the
#              list of the day before it, which is known by then. No module is removed.
#   onedir   : DiMNet only. The virtual graph holds the questions of one direction at a time (as LogCL and Re-Temp do).
# Added here: seeds, exact resume, a ties-counted-half ranking, plain-PyTorch stand-ins for DGL,
# torch_geometric and torch_scatter.
import os, sys, time, random, shutil, subprocess, importlib, types
import numpy as np

LIST_REPOS = {"retemp": ("https://github.com/adlnlp/re-temp.git", "af5b80ae9cc658efcd7c475884ce5e430ed4d092"),
              "dimnet": ("https://github.com/hhdo/DiMNet.git", "302e0365fddf98b93a444de8c8d82f1a2a32fadc")}
LIST_SHIMS = {
    "torch_scatter/__init__.py": """import torch


def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
    if index.dim() > 1:   # they only expand one index over the feature axis
        index = index[:, 0]
    d = src.dim() + dim if dim < 0 else dim
    if d != 0 or src.dim() != 2:
        raise ValueError("stand-in for torch_scatter: only [rows, features] over rows")
    ix = index.view(-1, 1).expand_as(src)
    new = src.new_zeros(dim_size, src.size(1))
    if reduce in ("sum", "add"):
        return new.scatter_add(0, ix, src)
    if reduce == "mean":
        n = src.new_zeros(dim_size).scatter_add(0, index, src.new_ones(len(index))).clamp(min=1)
        return new.scatter_add(0, ix, src) / n.view(-1, 1)
    return new.scatter_reduce(0, ix, src, {"max": "amax", "min": "amin"}[reduce], include_self=False)
""",
    "torch_geometric/__init__.py": "",
    "torch_geometric/data.py": """import torch


class Data:
    def __init__(self, **k):
        self.__dict__.update(k)

    def to(self, dev):
        self.__dict__.update({a: b.to(dev) for a, b in self.__dict__.items() if torch.is_tensor(b)})
        return self
""",
    "torch_geometric/utils.py": """import torch


def degree(index, num_nodes, dtype=None):
    return torch.zeros(num_nodes, device=index.device).scatter_add_(0, index, torch.ones(len(index), device=index.device))


def softmax(src, index):
    n, ix = int(index.max()) + 1, index.view(-1, 1).expand_as(src)
    top = src.detach().new_zeros(n, src.size(1)).scatter_reduce(0, ix, src.detach(), "amax", include_self=False)
    e = (src - top[index]).exp()
    return e / (e.new_zeros(n, src.size(1)).scatter_add(0, ix, e)[index] + 1e-16)
""",
    "torch_geometric/nn/conv.py": """import inspect
import torch


class MessagePassing(torch.nn.Module):
    \"\"\"Source to target, as in PyG: x_j is taken at edge_index[0], messages are gathered at edge_index[1].\"\"\"
    node_dim = -2

    def propagate(self, edge_index, size=None, **kw):
        n = next(v.size(0) for k, v in kw.items() if k == "node_emb")

        def pick(f, skip):
            return {a: kw[a[:-2]][edge_index[0]] if a.endswith("_j") else kw[a] for a in list(inspect.signature(f).parameters)[skip:]}
        m = self.message(**pick(self.message, 0))
        return self.update(self.aggregate(m, edge_index[1], n), **pick(self.update, 1))
""",
    "torch_geometric/nn/__init__.py": """import torch


class _Lin(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(b, a))
        torch.nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        return x @ self.weight.t()


class GCNConv(torch.nn.Module):
    \"\"\"PyG's GCNConv with its defaults: missing self-loops get weight 1, symmetric normalisation, bias.\"\"\"
    def __init__(self, a, b):
        super().__init__()
        self.lin = _Lin(a, b)
        self.bias = torch.nn.Parameter(torch.zeros(b))

    def forward(self, x, edge_index, edge_weight=None):
        n = x.size(0); s, d = edge_index; loop = s == d
        w = torch.ones(n, dtype=x.dtype, device=x.device); w[s[loop]] = edge_weight[loop]
        a = torch.arange(n, device=x.device)
        s, d, w = torch.cat([s[~loop], a]), torch.cat([d[~loop], a]), torch.cat([edge_weight[~loop], w])
        k = torch.zeros(n, dtype=x.dtype, device=x.device).scatter_add_(0, d, w).pow(-.5)
        k = k.masked_fill(k == float("inf"), 0)
        h = self.lin(x)
        return torch.zeros_like(h).index_add(0, d, h[s] * (k[s] * w * k[d]).view(-1, 1)) + self.bias
"""}


def fetch_list_models(root, log, which=("retemp", "dimnet")):
    out = {}
    for m in which:
        url, commit = LIST_REPOS[m]
        repo = os.path.join(root, m)
        if not os.path.exists(os.path.join(repo, ".git")):
            tmp = repo + ".tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            subprocess.run(["git", "clone", "-q", url, tmp], check=True)
            subprocess.run(["git", "-C", tmp, "checkout", "-q", commit], check=True)
            os.replace(tmp, repo)
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        if head != commit:
            raise RuntimeError(f"{m} checkout is at {head}, expected {commit}")
        log(f"{m} code at {repo} (commit {commit[:10]})")
        out[m] = repo
    return out


def _load(folder, names, extra=()):
    """Imports the authors' top-level modules under private names, because both repositories have a model.py and a utils.py."""
    keep = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    path = list(sys.path)
    sys.path[:0] = [folder, *extra]
    try:
        return {n: importlib.import_module(n) for n in names}
    finally:
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(keep)
        sys.path[:] = path


def _rows(d, n):
    a = np.loadtxt(os.path.join(d, n + ".txt"), dtype=np.int64)[:, :4]
    return a[np.argsort(a[:, 3], kind="stable")]


def _days(a):
    return [a[a[:, 3] == t][:, :3] for t in np.unique(a[:, 3])]


class ListRun:
    """Data, answer filter, ranking and the two list variants shared by both models. `data` is a folder in LogCL's layout."""
    needs_first = 1

    def __init__(self, data, arm):
        self.arm = arm
        tr, va, te = (_rows(data, n) for n in ("train", "valid", "test"))
        self.NE, self.NR = (len([l for l in open(os.path.join(data, f), encoding="utf-8") if l.strip()]) for f in ("entity2id.txt", "relation2id.txt"))
        self.days = _days(tr) + _days(va) + _days(te)
        self.n = [len(_days(x)) for x in (tr, va, te)]
        full = []
        for n, x in (("train", tr), ("valid", va), ("test", te)):
            f = os.path.join(data, n + "_filter.txt")
            full += _days(_rows(data, n + "_filter") if os.path.exists(f) else x)
        if len(full) != len(self.days):
            raise RuntimeError("the filter and the questions have different days")
        cut = int(os.environ.get("LCL_TEST_DAYS", "0"))                      # offline test hook only
        if cut:
            a, b, c = self.n
            pick = list(range(a - cut, a)) + [a, a + 1] + [a + b, a + b + 1]
            self.days, full, self.n = [self.days[i] for i in pick], [full[i] for i in pick], [cut, 2, 2]
        self.ans = []
        for x in full:
            d = {}
            for s, r, o in x.tolist():
                d.setdefault((s, r), set()).add(o); d.setdefault((o, r + self.NR), set()).add(s)
            self.ans.append(d)

    def inv(self, x):
        return np.stack([x[:, 2], x[:, 1] + self.NR, x[:, 0]], 1)

    def split(self, name):
        a, b, c = self.n
        return range(a, a + b) if name == "valid" else range(a + b, a + b + c)

    def train_days(self):
        return list(range(self.needs_first, self.n[0]))

    def ranks(self, trip, sc, i):
        """Filtered ranks from raw scores: ties counted half, and the authors' own rule. Re-Temp also filters the question's
        subject; DiMNet counts ties against the model."""
        import torch
        s2 = sc.double().clone()
        t = torch.from_numpy(trip).to(s2.device)
        true = s2.gather(1, t[:, 2:3])
        if not torch.isfinite(s2).all():
            raise RuntimeError("non-finite scores")
        ij = [(j, x) for j, (h, r, o) in enumerate(trip.tolist()) for x in self.ans[i][(h, r)] if x != o]
        if ij:
            ij = torch.as_tensor(ij, device=s2.device)
            s2[ij[:, 0], ij[:, 1]] = -float("inf")
        above, same = (s2 > true).sum(1), (s2 == true).sum(1) - 1
        half, theirs = 1 + above + same / 2, 1 + above + same
        if self.name == "Re-Temp":
            subj = s2.gather(1, t[:, :1])
            free = (t[:, 0] != t[:, 2])[:, None]
            theirs = half - ((free & (subj > true)).sum(1) + (free & (subj == true)).sum(1) / 2)
        return half.cpu().numpy(), theirs.cpu().numpy()

    def evaluate(self, split, arm=None):
        import torch
        arm = arm or self.arm
        self.model.eval()
        rh, rw, qs = [], [], []
        with torch.no_grad():
            for ti, i in enumerate(self.split(split)):
                f = self.days[i]; g = self.inv(f)
                for trip, sc in zip((f, g), self.scores(i, arm)):
                    a, b = self.ranks(trip, sc, i)
                    rh.append(a); rw.append(b); qs.append(np.c_[trip, np.full(len(trip), ti)])
        rh, rw = np.concatenate(rh), np.concatenate(rw)
        return dict(half_mrr=float((1 / rh).mean()), their_mrr=float((1 / rw).mean()), h1=float((rh <= 1).mean()), h3=float((rh <= 3).mean()),
                    h10=float((rh <= 10).mean()), n=len(rh)), dict(rank=rh, question=np.concatenate(qs))


class ReTempRun(ListRun):
    needs_first = 2                                                          # main.py skips days 0 and 1
    epochs, name = 30, "Re-Temp"

    def __init__(self, repo, shims, data, seed, device, arm):
        import torch
        super().__init__(data, arm)
        self.m = _load(repo, ["utils", "model"], [shims])
        self.args = types.SimpleNamespace(gpu=0 if device == "cuda" else "cpu", dropout=.2, n_hidden=200, n_layers=2, history_len=3, alpha=.5)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed); torch.cuda.set_device(0)
        self.dev = torch.device("cuda:0" if device == "cuda" else "cpu")
        self.model = self.m["model"].DQGCN(self.NE, self.NR, self.args).to(self.dev)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=.001, weight_decay=1e-5)
        U = self.m["utils"]
        self.err = [[U.get_entity_related_relation(x, self.NE, self.NR) for x in (d, self.inv(d))] for d in self.days]

    def inputs(self, i, arm):
        import torch
        U = self.m["utils"]
        a = max(0, i - self.args.history_len)
        gl = [U.build_sub_graph(self.NE, self.NR, np.concatenate([d, self.inv(d)]), self.args.gpu) for d in self.days[a:i]]
        e = self.err[i if arm == "released" else i - 1]
        return gl, torch.tensor([float(a)], device=self.dev), [U.sparse_mx_to_torch_sparse_tensor(x).to(self.dev) for x in e]

    def train_step(self, i):
        import torch
        gl, tl, e = self.inputs(i, self.arm)
        f = self.days[i]
        t = [torch.from_numpy(x).long().to(self.dev) for x in (f, self.inv(f))]
        loss = self.model.get_loss(gl, tl, t[0], e[0]) + self.model.get_loss(gl, tl, t[1], e[1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step(); self.opt.zero_grad()
        return loss.item()

    def scores(self, i, arm):
        import torch
        gl, tl, e = self.inputs(i, arm)
        f = self.days[i]
        t = [torch.from_numpy(x).long().to(self.dev) for x in (f, self.inv(f))]
        return torch.log(self.model.predict(gl, tl, t[0], t[1], e[0], e[1])).split(len(f))

    def stop(self, st, ep, v):
        """main.py: no new best for more than 5 epochs."""
        return v < st["best"] and ep - st["best_epoch"] > 5


class DiMNetRun(ListRun):
    epochs, name, H = 60, "DiMNet", 10                                    # H: --history_len of the README command

    def __init__(self, repo, shims, data, seed, device, arm):
        import torch
        super().__init__(data, arm)
        self.m = _load(os.path.join(repo, "src"), ["layers", "decoder", "model"], [shims])
        Data = self.m["model"].Data
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed); torch.cuda.set_device(0)
        self.dev = torch.device("cuda:0" if device == "cuda" else "cpu")
        # README command: --history_len 10 --num_head 4 --num_ly 3 --topk 50 --decay 1e-4; the rest are config.py defaults
        self.model = self.m["model"].DiMNet(dim=128, num_layer=3, num_relation=self.NR, num_node=self.NE, message_func="transe", aggregate_func="pna",
                                            short_cut=True, layer_norm=True, activation="rrelu", history_len=self.H, topk=50, input_dropout=.2,
                                            hidden_dropout=.2, feat_dropout=.2, num_head=4).to(self.dev)
        with torch.no_grad():                                                # their code leaves this matrix as uninitialised memory,
            self.model.dyn_weight.zero_()                                    # which can hold anything; zeros make the run repeatable
        bad = [k for k, v in self.model.state_dict().items() if not torch.isfinite(v).all()]
        if bad:
            raise RuntimeError(f"DiMNet: non-finite start values in {bad}")
        self.opt = torch.optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.g = []
        for d in self.days:
            x = torch.from_numpy(np.concatenate([d, self.inv(d)])).long()
            self.g.append(Data(edge_index=torch.stack([x[:, 0], x[:, 2]]), edge_type=x[:, 1], num_nodes=self.NE).to(self.dev))
        self.their_graph = self.model.gen_virtual_graph

    def run(self, i, arm):
        """Their forward pass. For `strict` and `onedir` only the questions that build the virtual graph change."""
        import torch
        import torch.nn.functional as F
        M, hist = self.model, [self.g[j] for j in range(max(0, i - self.H), i)]
        f = self.days[i]; both = torch.from_numpy(np.concatenate([f, self.inv(f)])[:, [0, 2, 1]]).long().to(self.dev)     # h, t, r
        if arm == "released":
            return M(hist, both)
        if arm == "onedir":
            a, b = M(hist, both[:len(f)]), M(hist, both[len(f):])
            return torch.cat([a[0], b[0]]), (a[1] + b[1]) / 2
        p = self.days[i - 1]; prev = torch.from_numpy(np.concatenate([p, self.inv(p)])[:, [0, 2, 1]]).long().to(self.dev)
        dec, seen = M.decoder.forward, []

        def two_step(emb, rel, trip, mode="test"):                           # first call: yesterday's questions; second: today's
            seen.append(1)
            return dec(emb, rel, prev[:, [0, 2, 1]] if len(seen) == 1 else trip, mode=mode)
        M.decoder.forward = two_step
        M.gen_virtual_graph = lambda score, hr: self.their_graph(score, prev[:, [0, 2]])
        try:
            out = M(hist, both)
        finally:
            del M.decoder.forward, M.gen_virtual_graph
        if len(seen) != 2:
            raise RuntimeError("DiMNet: the decoder was not called twice")
        return out

    def train_step(self, i):
        import torch
        f = self.days[i]
        pred, cl = self.run(i, self.arm)
        loss = self.model.get_loss(pred, torch.from_numpy(np.concatenate([f[:, 2], f[:, 0]])).long().to(self.dev)) + cl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step(); self.opt.zero_grad()
        return loss.item()

    def scores(self, i, arm):
        return self.run(i, arm)[0].split(len(self.days[i]))

    def stop(self, st, ep, v):
        """main.py: patience 10, counted down by every epoch without a new best."""
        return ep - st["best_epoch"] >= 10


LIST_MODELS = {"retemp": ReTempRun, "dimnet": DiMNetRun}
LIST_ARMS = {"retemp": ("released", "strict"), "dimnet": ("released", "onedir", "strict")}


def list_preflight(kind, repo, shims, data, device, log):
    """Before training: one training step per arm is finite; the released scores change when half of the day's other
    questions are removed; the strict scores do not."""
    import torch
    out = {}
    R = LIST_MODELS[kind](repo, shims, data, 0, device, "released")
    i, f = 12 if R.n[0] > 12 else R.n[0] - 1, None
    for arm in LIST_ARMS[kind]:
        R.arm = arm; R.model.train(); out[arm] = R.train_step(i)
        if not np.isfinite(out[arm]):
            raise RuntimeError(f"{kind} preflight: {arm} loss {out[arm]}")
    R.model.eval()
    f = R.days[i]; k = len(f) // 2; d = {}
    for arm in ("released", "strict"):
        with torch.no_grad():
            a = R.scores(i, arm)[0][:k]
            R.days[i] = f[:k]
            if kind == "retemp":
                e0 = R.err[i]; R.err[i] = [R.m["utils"].get_entity_related_relation(x, R.NE, R.NR) for x in (f[:k], R.inv(f[:k]))]
            b = R.scores(i, arm)[0]
            R.days[i] = f
            if kind == "retemp":
                R.err[i] = e0
        d[arm] = (a.softmax(1) - b.softmax(1)).abs().max().item()
    if d["strict"] > 1e-5 or not d["released"] > 10 * max(d["strict"], 1e-9):
        raise RuntimeError(f"{kind} preflight: list effect {d}")
    log(f"    preflight {R.name}: OK. Removing half of the day's questions changes released scores by {d['released']:.1e} and strict by "
        f"{d['strict']:.1e}; first losses " + ", ".join(f"{a} {x:.3f}" for a, x in out.items()))


def run_list_model(kind, repo, shims, data, tag, seed, arm, log, ck, device, max_epochs=None):
    """Their training loop: days in random order, validation after every epoch, best filtered validation MRR, their
    stopping rule, then one test of the best epoch. Exact resume."""
    import torch
    R = LIST_MODELS[kind](repo, shims, data, seed, device, arm)
    last, what = max_epochs or R.epochs, f"{R.name} {arm} {tag} seed {seed}"
    st = ck.load("state")
    if st is None:
        st = dict(epoch=0, order=None, losses=[], best=-1.0, best_epoch=-1, best_state=None, hist=[], stop=False, sec=0.0)
        log(f"    {what}: fresh start")
    else:
        R.model.load_state_dict(st["model"]); R.opt.load_state_dict(st["opt"])
        random.setstate(st["py"]); np.random.set_state(st["np"]); torch.set_rng_state(st["torch"])
        if st["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda"])
        log(f"    {what}: resumed at epoch {st['epoch']}, {len(st['order'] or [])} days left in it")

    def save():
        st.update(model=R.model.state_dict(), opt=R.opt.state_dict(), py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                  cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        ck.save("state", st)

    while not st["stop"] and st["epoch"] < last:
        t0 = time.time()
        R.model.train()
        if st["order"] is None:
            st["order"] = R.train_days(); random.shuffle(st["order"])
        while st["order"]:
            st["losses"].append(R.train_step(st["order"].pop(0)))
            if ck.due("state") and st["order"]:
                st["sec"] += time.time() - t0; t0 = time.time()
                save()
        ep, va = st["epoch"], R.evaluate("valid")[0]
        v = va["half_mrr"]
        if v >= st["best"]:
            st.update(best=v, best_epoch=ep, best_state={a: b.detach().cpu().clone() for a, b in R.model.state_dict().items()})
        else:
            st["stop"] = bool(R.stop(st, ep, v))
        mins = (st["sec"] + time.time() - t0) / 60
        st["hist"].append(dict(epoch=ep, loss=float(np.mean(st["losses"])), valid=va, min=mins))
        log(f"    {what}, epoch {ep}: loss {st['hist'][-1]['loss']:.4f}, valid MRR {100 * v:.2f}, best {100 * st['best']:.2f} at epoch {st['best_epoch']}, measured {mins:.2f} min")
        st.update(epoch=ep + 1, order=None, losses=[], sec=0.0)
        save()
    R.model.load_state_dict(st["best_state"])
    te, dump = R.evaluate("test")
    out, dumps = dict(model=kind, arm=arm, data=tag, seed=seed, best_epoch=st["best_epoch"], valid=st["best"], epochs=st["epoch"], history=st["hist"], test=te), {"test": dump}
    if arm == "released":
        out["test_strict_scoring"], dumps["test_strict_scoring"] = R.evaluate("test", arm="strict")
    log(f"    {what}: test MRR {100 * te['half_mrr']:.2f} (ties half)")
    return out, dumps


def write_list_shims(base_dir):
    """Adds plain-PyTorch stand-ins for the few torch_geometric and torch_scatter calls DiMNet makes."""
    for rel, src in LIST_SHIMS.items():
        f = os.path.join(base_dir, rel)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "w") as fh:
            fh.write(src)
    return base_dir
