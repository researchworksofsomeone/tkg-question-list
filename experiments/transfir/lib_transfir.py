# ------------------------------------------------------------------------------------------------- TransFIR
# Runs the official TransFIR code (ICLR 2026, github.com/zhaodazhuang2333/TransFIR, pinned commit) with its released ICEWS14 settings.
# The model writes the questions of a day into the table in which all candidates are scored: each entity asked about gets the
# representation of its question, and the questions, averaged per cluster, are added to all other entities. The arms differ only in the
# questions that are written into this table:
#   released  : the day's questions of the same direction (their code)
#   strict    : none. This equals their own switch no_drift, applied to the cluster score as well
#   yesterday : the questions of the previous day, same direction
# Settings: `own` = their split (50/20/30 of the days), unfiltered ranks, new entities, best epoch by validation MRR on new entities.
# Otherwise the RE-GCN split, time-aware filter, best epoch by validation MRR over both directions. Ties count half in both.
# Authors' code, unchanged: layers, codebook, decoder, loss, learning rate, early stopping, two updates per day (one per direction).
# Changed here, for speed or a fixed result: anomaly detection off; the event chains are cut out with arrays instead of a loop per question,
# and among events of equally similar relations the most recent are kept (theirs is unspecified); an entity asked about twice keeps
# its last question (their result on a GPU is not fixed); seeds; exact resume.
import copy, os, random, shutil, subprocess, sys, time, types
import numpy as np

TRANSFIR_URL = "https://github.com/zhaodazhuang2333/TransFIR.git"
TRANSFIR_COMMIT = "0ccc729"
TF_CFG = dict(chain=30, layers=3, dim=768, codes=50, heads=8, dropout=0.1, lr=1e-4, wd=1e-5, patience=10, window=14, cut=150)   # their README and defaults
TF_DATA = "ICEWS14"
BERT = "google-bert/bert-base-uncased"


def fetch_transfir(root, log):
    repo = os.path.join(root, "TransFIR")
    if not os.path.exists(os.path.join(repo, "model.py")):
        tmp = repo + ".tmp"; shutil.rmtree(repo, ignore_errors=True); shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", TRANSFIR_URL, tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "-q", TRANSFIR_COMMIT], check=True)
        os.replace(tmp, repo)
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if not head.startswith(TRANSFIR_COMMIT):
        raise RuntimeError(f"TransFIR checkout is at {head}, expected {TRANSFIR_COMMIT}")
    log(f"TransFIR code at {repo} (commit {head[:10]})")
    return repo


def entity_names(path):
    """word_embedding.py: the name before the id, underscores as spaces, without brackets."""
    out = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        w = line.split()
        if int(w[-1]) != i:
            raise RuntimeError(f"{path}: line {i} holds id {w[-1]}")
        out.append(" ".join(w[:-1]).strip().replace("_", " ").replace("(", "").replace(")", ""))
    return out


def bert_vectors(names, device, log):
    """word_embedding.py: first-token vector of BERT for every entity name, one name at a time."""
    import torch
    from transformers import BertModel, BertTokenizer
    tok, m = BertTokenizer.from_pretrained(BERT), BertModel.from_pretrained(BERT).to(device).eval()
    out = np.zeros((len(names), 768), dtype=np.float32); t0 = time.time()
    with torch.no_grad():
        for i, n in enumerate(names):
            out[i] = m(**tok(n, return_tensors="pt", add_special_tokens=True).to(device)).last_hidden_state[0, 0].float().cpu().numpy()
    if not np.isfinite(out).all() or len(np.unique(out.round(4), axis=0)) < 0.95 * len({n.lower() for n in names}):
        raise RuntimeError("the BERT name vectors are not usable")
    log(f"BERT vectors for {len(names)} entity names in {time.time() - t0:.0f} s")
    return out


def _once(s, a, b):
    if s.count(a) != 1:
        raise RuntimeError(f"TransFIR code: expected one occurrence, found {s.count(a)}: {a[:80]}")
    return s.replace(a, b)


def transfir_modules(repo, device):
    """Their model.py twice: `orig` with only the fixed device name changed, `mod` with the list as an input."""
    src = open(os.path.join(repo, "model.py"), encoding="utf-8").read()
    src = _once(src, "torch.tensor(np.load(word_embedding_path), dtype=torch.float).to('cuda')", f"torch.tensor(np.load(word_embedding_path), dtype=torch.float).to({device!r})")
    pyg = {k: types.ModuleType(k) for k in ("torch_geometric", "torch_geometric.nn", "torch_geometric.utils", "torch_geometric.nn.conv")}
    for k, names in (("torch_geometric.nn", "GCNConv GraphConv SAGEConv GATConv"), ("torch_geometric.utils", "degree scatter"), ("torch_geometric.nn.conv", "MessagePassing")):
        for n in names.split():
            setattr(pyg[k], n, None)   # imported by their file and never used
    old = {k: sys.modules.get(k) for k in pyg}; sys.modules.update(pyg)
    try:
        orig = types.ModuleType("transfir_orig"); exec(compile(src, "transfir_model.py", "exec"), orig.__dict__)
        i = src.index("class MyModel(nn.Module)"); a, b = src[:i], src[i:]
        b = _once(b, "\t\ttorch.autograd.set_detect_anomaly(True)\n", "")
        b = _once(b, "\t\tquery_embedding = query_embedding + relation\n",
                  "\t\tquery_embedding = query_embedding + relation\n\t\tif self.encode_only:\n\t\t\treturn query_embedding\n"
                  "\t\tlist_entity, list_embedding = self.the_list(query_entity, query_embedding)\n")
        b = _once(b, "\t\t\tstatic_entity_embedding[query_entity] = static_entity_embedding[query_entity] + query_embedding\n",
                  "\t\t\tkeep_u, keep_i = self.last_of(list_entity)\n"
                  "\t\t\tstatic_entity_embedding[keep_u] = static_entity_embedding[keep_u] + list_embedding[keep_i]\n")
        b = _once(b, "query_onto = pseudo_onto_idx[query_entity]", "query_onto = pseudo_onto_idx[list_entity]")
        b = _once(b, "drift_embedding.index_add_(0, query_onto, query_embedding)", "drift_embedding.index_add_(0, query_onto, list_embedding)")
        b = _once(b, "query_entity_unique = query_entity.unique()", "in_list = torch.zeros(self.num_ents, dtype=torch.bool, device=query_entity.device); in_list[list_entity] = True")
        b = _once(b, "torch.tensor([i for i in range(self.num_ents) if i not in query_entity_unique])", "(~in_list).nonzero(as_tuple=True)[0]")
        mod = types.ModuleType("transfir_mod"); exec(compile(a + b, "transfir_model_list.py", "exec"), mod.__dict__)
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    m = open(os.path.join(repo, "main.py"), encoding="utf-8").read()   # two functions of main.py, by text; the file itself redirects the output
    ns = dict(mod.__dict__)
    for f, end in (("get_embedding_only_one_hop", "\n\ndef prepare_data_one_hop_chain("), ("get_init_embedding", "\ndef set_random_seed(")):
        i = m.index(f"def {f}("); exec(compile(m[i:m.index(end, i)], "transfir_main.py", "exec"), ns)
    return orig, mod, ns


def last_of(e):
    """Position of the last question of every entity in the list."""
    import torch
    u, inv = torch.unique(e, return_inverse=True)
    if len(e) == 0:
        return u, inv
    p = torch.argsort(inv * len(e) + torch.arange(len(e), device=e.device))
    return u, p[torch.bincount(inv, minlength=len(u)).cumsum(0) - 1]


class TransFIRRun:
    def __init__(self, repo, data_dir, names_npy, seed, device, arm, own, log):
        import torch
        assert arm in ("released", "strict", "yesterday"), arm
        self.arm, self.own, self.dev, self.c = arm, own, torch.device(device), TF_CFG
        c, rd = self.c, lambda f: np.loadtxt(os.path.join(data_dir, f), dtype=np.int64)[:, :4]
        self.NE, self.NR = (int(x) for x in open(os.path.join(data_dir, "stat.txt")).read().split()[:2])
        sp = [rd(f + ".txt") for f in ("train", "valid", "test")]; x = np.concatenate(sp); self.times = np.unique(x[:, 3]); n = len(self.times)
        self.days = [x[x[:, 3] == t] for t in self.times]
        if own:   # main.py: 50/20/30 of the days; the last two test days are left out, as in their loop
            a, b = int(n * 0.5), int(n * (0.5 + 0.2)); self.part = dict(train=range(a), valid=range(a, b), test=range(b, n - 2))
        else:
            k = np.searchsorted(self.times, [sp[1][:, 3].min(), sp[2][:, 3].min()]); self.part = dict(train=range(k[0]), valid=range(k[0], k[1]), test=range(k[1], n))
            if sp[0][:, 3].max() >= sp[1][:, 3].min() or sp[1][:, 3].max() >= sp[2][:, 3].min():
                raise RuntimeError("the splits overlap in time")
        d = int(os.environ.get("LCL_TEST_DAYS", "0"))   # offline test hook only
        if d:
            self.part = {k: list(v)[:d if k == "train" else 2] for k, v in self.part.items()}
        self.ans = {}
        for s in ("valid", "test"):
            f = os.path.join(data_dir, s + "_filter.txt")   # one-row data only: every true fact, dropped copies too
            z = rd(s + "_filter.txt") if os.path.exists(f) else np.concatenate([self.days[k] for k in self.part[s]])
            for h, r, o, t in z.tolist():
                self.ans.setdefault((t, h, r), set()).add(o); self.ans.setdefault((t, o, r + self.NR), set()).add(h)
        # events of every entity in both directions, sorted by entity and day; the chain of a question is a slice of this array
        day = np.searchsorted(self.times, x[:, 3]); e = np.concatenate([np.c_[x, day], np.c_[x[:, 2], x[:, 1] + self.NR, x[:, 0], x[:, 3], day]])
        e = e[np.lexsort((e[:, 1], e[:, 4], e[:, 0]))]; self.key = e[:, 0] * n + e[:, 4]; self.n = n
        self.ev = torch.from_numpy(e[:, :4]).to(self.dev)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if device != "cpu":
            torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic = True
        self.orig, self.mod, self.ns = transfir_modules(repo, device)
        self.emb = self.init_embedding(names_npy, device)
        kw = dict(num_heads=c["heads"], entity_dim=c["dim"], relation_dim=c["dim"], num_layers=c["layers"], dropout=c["dropout"], word_embedding=True,
                  word_embedding_path=names_npy, layer_norm=True, word_embedding_dim=768, num_code=c["codes"], ablation="None", device=device)
        self.make = lambda M: self.fixed(M.MyModel(self.NE, self.NR, **kw).to(self.dev))
        m = self.model = self.make(self.mod); m.encode_only, m.the_list, m.last_of = False, None, last_of
        self.w = list(m.parameters()) + [self.emb[k] for k in ("relation_embedding", "cls_embedding", "missing_embedding")]
        self.opt = torch.optim.Adam(self.w, lr=c["lr"], weight_decay=c["wd"])

    def init_embedding(self, npy, device):
        import torch
        f = self.ns["get_init_embedding"]; to = torch.Tensor.to
        if device == "cpu":   # their function names 'cuda' once; offline test only
            torch.Tensor.to = lambda s, *a, **k: to(s, *("cpu" if x == "cuda" else x for x in a), **k)
        try:
            return f(npy, self.NE, self.NR, self.c["dim"], device=self.dev)
        finally:
            torch.Tensor.to = to

    @staticmethod
    def fixed(m):
        """Their nn.Parameter(...).to('cuda') is a copy outside the parameter list, so on a GPU these four tables keep their random start.
        Kept so on every device, and saved with the model."""
        import torch
        for k in ("relation_embedding", "empty_embedding", "cls_embedding", "filling_embedding"):
            v = getattr(m, k).detach().clone(); delattr(m, k); m.register_buffer(k, v)
        return m

    def questions(self, d, inv):
        import torch
        a = self.days[d]
        if inv:
            a = np.c_[a[:, 2], a[:, 1] + self.NR, a[:, 0], a[:, 3]]
        return torch.from_numpy(a).to(self.dev)

    def chains(self, q, d):
        """The subject's events of the last 14 days before day d (at most 150); of these the 30 whose relation is most similar to the question's."""
        import torch
        c = self.c; s = q[:, 0].cpu().numpy() * self.n
        hi = np.searchsorted(self.key, s + d); lo = np.maximum(np.searchsorted(self.key, s + (d - c["window"] if d >= c["window"] else 0)), hi - c["cut"])
        hi, lo = (torch.from_numpy(v).to(self.dev)[:, None] for v in (hi, lo))
        i = hi - 1 - torch.arange(c["cut"], device=self.dev)[None]; ok = i >= lo; e = self.ev[i.clamp(min=0)]   # newest first
        R = self.emb["relation_embedding"].detach()
        sim = torch.einsum("bd,bkd->bk", R[q[:, 1]], R[e[:, :, 1]]).masked_fill(~ok, -float("inf"))
        p = sim.sort(dim=1, descending=True, stable=True)[1][:, :c["chain"]].sort(dim=1)[0]
        e, ok = e.gather(1, p[:, :, None].expand(-1, -1, 4)).clone(), ok.gather(1, p)
        e[:, :, 3] = q[:, 3:4] - e[:, :, 3]; e[~ok] = -1
        return e

    def embed(self, q, d):
        return self.ns["get_embedding_only_one_hop"](q[:, 0], self.chains(q, d), self.emb, self.model, device=str(self.dev))

    def forward(self, d, inv, q=None):
        import torch
        q = self.questions(d, inv) if q is None else q; m = self.model; empty = (q[:0, 0], torch.zeros(0, self.c["dim"], device=self.dev))
        if self.arm == "released":
            m.the_list = lambda e, x: (e, x)
        elif self.arm == "strict" or d == 0:
            m.the_list = lambda e, x: empty
        else:
            y = self.questions(d - 1, inv); m.encode_only = True
            try:
                z = m(y, *self.embed(y, d - 1), self.emb)
            finally:
                m.encode_only = False
            m.the_list = lambda e, x: (y[:, 0], z)
        return m(q, *self.embed(q, d), self.emb)

    def train_step(self, d, inv):
        import torch
        loss = self.forward(d, inv)[1]; loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step(); self.opt.zero_grad()
        return loss.item()

    def new_entity(self, split):
        """utils.get_emerging_index: rows with an entity not seen on any earlier day (validation: outside training; test: outside both)."""
        known = {int(v) for k in range(self.part[split][0]) for v in np.unique(self.days[k][:, [0, 2]])}; out = {}
        for d in self.part[split]:
            a = self.days[d]; out[d] = np.array([h not in known or o not in known for h, o in a[:, [0, 2]].tolist()]); known |= set(a[:, [0, 2]].ravel().tolist())
        return out

    def evaluate(self, split):
        import torch
        self.model.eval(); rk, qs, new = [], [], []; fresh = self.new_entity(split)
        with torch.no_grad():
            for d in self.part[split]:
                for inv in (0, 1):
                    q = self.questions(d, inv); s = self.forward(d, inv)[0].double()
                    if not torch.isfinite(s).all():
                        raise RuntimeError("TransFIR: non-finite scores")
                    true = s.gather(1, q[:, 2:3])
                    if not self.own:
                        ij = [(j, x) for j, (h, r, o, t) in enumerate(q.tolist()) for x in self.ans[(t, h, r)] if x != o]
                        if ij:
                            ij = torch.as_tensor(ij, device=self.dev); s[ij[:, 0], ij[:, 1]] = -float("inf")
                    rk.append((1 + (s > true).sum(1) + ((s == true).sum(1) - 1) / 2).cpu().numpy())
                    qs.append(np.c_[q[:, :3].cpu().numpy(), np.full(len(q), d - self.part[split][0])]); new.append(fresh[d])
        rk, qs, new = (np.concatenate(v) for v in (rk, qs, new)); o = qs[:, 1] < self.NR
        f = lambda v: dict(half_mrr=float((1 / v).mean()), h1=float((v <= 1).mean()), h3=float((v <= 3).mean()), h10=float((v <= 10).mean()), n=len(v))
        return dict(f(rk), object_mrr=float((1 / rk[o]).mean()), subject_mrr=float((1 / rk[~o]).mean()), new=f(rk[new])), dict(rank=rk, question=qs, new=new)

    def state(self):
        return dict(model=self.model.state_dict(), emb={k: v.detach() for k, v in self.emb.items()})

    def load(self, st):
        import torch
        self.model.load_state_dict(st["model"])
        with torch.no_grad():
            for k, v in self.emb.items():
                v.copy_(st["emb"][k].to(v.device))


def transfir_preflight(repo, data_dir, names_npy, own, log, device):
    """Before training: (1) the model with the list as an input gives the scores of their untouched model; (2) the chains hold the events
    their loop selects; (3) a score depends on the day's other questions only in the released arm; (4) answers are never read;
    (5) one step per arm changes the weights; then memory and time are measured."""
    import torch
    out, A = {}, {a: TransFIRRun(repo, data_dir, names_npy, 0, device, a, own, log) for a in ("released", "strict", "yesterday")}
    R = A["released"]; d = R.part["train"][min(40, len(R.part["train"]) - 1)]
    T = R.make(R.orig); T.load_state_dict(R.model.state_dict()); q = R.questions(d, 0); uq = q[last_of(q[:, 0])[1]]
    with torch.no_grad():
        for mode in (True, False):   # one question per entity, where their result is defined on every device
            for m in (T, R.model):
                m.train(mode)
                for x in m.modules():
                    if isinstance(x, (torch.nn.Dropout, torch.nn.MultiheadAttention)):
                        x.eval()
            emb = R.embed(uq, d); a, la = T(uq, *emb, R.emb); torch.autograd.set_detect_anomaly(False)
            T.load_state_dict(R.model.state_dict()); b, lb = R.forward(d, 0, uq)
            out[f"same as theirs, {'train' if mode else 'eval'}"] = max((a - b).abs().max().item(), (la - lb).abs().item())
            T.load_state_dict(R.model.state_dict())
        ch, bad, seen = R.chains(q, d).cpu().numpy(), 0, 0; E = R.emb["relation_embedding"].detach(); ev = R.ev.cpu().numpy(); t = R.times
        for j, (h, r, o, tm) in enumerate(q.tolist()):
            H = ev[(ev[:, 0] == h) & (ev[:, 3] < tm) & (ev[:, 3] >= (t[d - 14] if d >= 14 else -1))]
            if not 0 < len(H) <= 150:
                continue
            k = min(30, len(H)); v = E[torch.as_tensor(H[:, 1], device=E.device)] @ E[r]; x = ch[j][ch[j][:, 0] >= 0]; seen += 1
            if len(H) <= 30:
                bad += {tuple(z) for z in x.tolist()} != {(*z[:3], tm - z[3]) for z in H.tolist()}
            else:
                got = (E[torch.as_tensor(x[:, 1], device=E.device)] @ E[r]).sort(descending=True)[0]
                bad += len(x) != k or not torch.allclose(got, v.topk(k)[0], atol=1e-5)
        out["wrong chains"] = f"{bad} of {seen}"
        for a, X in A.items():
            X.load(R.state()); X.model.eval(); f = X.forward(d, 0)[0].exp(); one = X.forward(d, 0, q[:5])[0].exp()   # five, because their decoder skips a layer for a single question
            out["others matter, " + a] = ((f[:5] - one).abs().max() / one.max()).item()
            z = q.clone(); z[:, 2] = z[torch.randperm(len(z), device=z.device), 2]; out["answers matter, " + a] = (X.forward(d, 0, z)[0].exp() - f).abs().max().item()
    v = {k: x for k, x in out.items() if k != "wrong chains"}
    if bad or seen < 20 or any(v[f"same as theirs, {m}"] > 1e-3 for m in ("train", "eval")) or any(v["answers matter, " + a] > 1e-6 for a in A) \
            or max(v["others matter, strict"], v["others matter, yesterday"]) > 1e-3 or v["others matter, released"] < max(1e-3, 20 * v["others matter, strict"]):
        raise RuntimeError(f"TransFIR preflight: {out}")
    log(f"    preflight TransFIR {os.path.basename(data_dir)}{' own setting' if own else ''}: OK. {out}")
    del T
    for a, X in A.items():
        X.model.train(); w = X.model.project.weight.detach().clone(); days = list(X.part["train"]); big = max(days, key=lambda k: len(X.days[k]))
        if device != "cpu":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        l = X.train_step(big or 1, 0)
        if not np.isfinite(l) or torch.equal(w, X.model.project.weight):
            raise RuntimeError(f"TransFIR preflight: the training step failed, loss {l}")
        t0 = time.time(); pick = np.linspace(1, len(days) - 1, 2 if device == "cpu" else 12)
        for k in pick:
            for inv in (0, 1):
                X.train_step(days[int(k)], inv)
        sec = (time.time() - t0) / len(pick)
        gb = f"{torch.cuda.max_memory_allocated() / 1e9:.1f} of {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB GPU memory, " if device != "cpu" else ""
        log(f"    measured, {a}: {gb}{sec:.2f} s per training day, so about {sec * len(days) / 60:.1f} min of training per epoch")


def run_transfir(repo, data_dir, names_npy, seed, arm, own, log, ck, device, max_epochs=None):
    """main.py's loop: days in order, two updates per day, validation after every epoch, stop after 11 epochs without a new best (their
    patience of 10), then test the best epoch. Exact resume."""
    import torch
    R = TransFIRRun(repo, data_dir, names_npy, seed, device, arm, own, log); last = max_epochs or 1000; days = list(R.part["train"]); tag = f"TransFIR {arm} {os.path.basename(data_dir)}{' own setting' if own else ''} seed {seed}"
    st = ck.load("transfir")
    if st is None:
        st = dict(epoch=0, pos=0, losses=[], best=0.0, best_epoch=-1, bad=0, best_state=None, hist=[], stop=False, sec=0.0); log(f"    {tag}: fresh start")
    else:
        R.load(st["now"]); R.opt.load_state_dict(st["opt"]); random.setstate(st["py"]); np.random.set_state(st["np"]); torch.set_rng_state(st["torch"])
        if st["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda"])
        log(f"    {tag}: resumed at epoch {st['epoch']}, day {st['pos']}")

    def save():
        st.update(now=R.state(), opt=R.opt.state_dict(), py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                  cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        ck.save("transfir", st)

    while not st["stop"] and st["epoch"] < last:
        t0 = time.time(); R.model.train()
        while st["pos"] < len(days):
            for inv in (0, 1):
                st["losses"].append(R.train_step(days[st["pos"]], inv))
            st["pos"] += 1
            if ck.due("transfir"):
                st["sec"] += time.time() - t0; t0 = time.time(); save()
        ep, v = st["epoch"], R.evaluate("valid")[0]; rec = dict(epoch=ep, loss=float(np.mean(st["losses"])), valid=v)
        if not np.isfinite(rec["loss"]):
            raise RuntimeError(f"{tag}: loss {rec['loss']} at epoch {ep}")
        x = v["new"]["half_mrr"] if own else v["half_mrr"]
        if x > st["best"]:
            st.update(best=x, best_epoch=ep, bad=0, best_state=copy.deepcopy({a: {k: t.detach().cpu() for k, t in b.items()} for a, b in R.state().items()}))
        else:
            st["bad"] += 1; st["stop"] = st["bad"] > R.c["patience"]
        rec["min"] = (st["sec"] + time.time() - t0) / 60; st["hist"].append(rec)
        log(f"    {tag} epoch {ep}: loss {rec['loss']:.4f}, valid MRR {100 * v['half_mrr']:.2f}, new entities {100 * v['new']['half_mrr']:.2f}, best {100 * st['best']:.2f} at epoch {st['best_epoch']}, measured {rec['min']:.1f} min")
        st.update(epoch=ep + 1, pos=0, losses=[], sec=0.0)
        if ck.due("transfir") or st["stop"] or st["epoch"] == last:   # a save is about 0.5 GB, so not after every short epoch
            save()
    if st["best_state"] is None:
        raise RuntimeError(f"{tag}: no validated epoch")
    R.load(st["best_state"]); te, dump = R.evaluate("test")
    log(f"    {tag}: test MRR {100 * te['half_mrr']:.2f}, new entities {100 * te['new']['half_mrr']:.2f} ({te['new']['n']} questions)")
    return dict(arm=arm, own=own, seed=seed, best_epoch=st["best_epoch"], valid=st["best"], epochs=st["epoch"], history=st["hist"], test=te), {"test": dump}
