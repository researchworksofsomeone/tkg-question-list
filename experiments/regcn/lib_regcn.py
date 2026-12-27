# ------------------------------------------------------------------------------------------------- RE-GCN in TransFIR's setting
# Runs the official RE-GCN code (SIGIR 2021, github.com/Lee-zix/RE-GCN, pinned commit) in the evaluation setting of the TransFIR paper (ICLR 2026):
# 50/20/30 of the days, the last two test days left out, no filter, questions with an entity that appears on no earlier day, ties counted half.
# RE-GCN answers each question from the last days only; it never sees the other questions of the day.
# Settings of its README and paper (Section 5.1.4): 200 dimensions, 2 layers, history 3 on ICEWS14 and 6 on ICEWS18, word graph, angle 10, lr 0.001.
# Authors' code, unchanged: model, decoder, losses, optimizer, clipping, one update per training day in random order.
# Changed here: the best epoch is chosen and training is stopped as for TransFIR (validation MRR on new entities, 11 epochs without a new best);
# the epoch their rule would choose (validation MRR over all questions, among the epochs trained) is scored too. For speed: graphs are built once and
# the mean over the entities of a relation is one call instead of a loop. For a fixed result: words are numbered in sorted order; seeds; exact resume.
import copy, importlib, os, random, shutil, subprocess, sys, time, types
import numpy as np

REGCN_URL, REGCN_COMMIT = "https://github.com/Lee-zix/RE-GCN.git", "bc64211"
TF_URL, TF_COMMIT = "https://github.com/zhaodazhuang2333/TransFIR.git", "0ccc729"   # only its data files are used
HISTORY = {"ICEWS14": 3, "ICEWS18": 6}
PATIENCE = 10
RG_LOOP = """            for span, r_idx in zip(g.r_len, g.uniq_r):
                x = temp_e[span[0]:span[1],:]
                x_mean = torch.mean(x, dim=0, keepdim=True)
                x_input[r_idx] = x_mean
"""


def fetch_pinned(root, name, url, commit, probe, log):
    repo = os.path.join(root, name)
    if not os.path.exists(os.path.join(repo, probe)):
        tmp = repo + ".tmp"; shutil.rmtree(repo, ignore_errors=True); shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", url, tmp], check=True); subprocess.run(["git", "-C", tmp, "checkout", "-q", commit], check=True); os.replace(tmp, repo)
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if not head.startswith(commit):
        raise RuntimeError(f"{name} is at {head}, expected {commit}")
    log(f"{name} at {repo} (commit {head[:10]})"); return repo


def rg_modules(repo, shims):
    """Their model, and the same file with the relation loop replaced by one call. rgcn.knowledge_graph only reads files and needs rdflib, so it is left out."""
    for p in (repo, shims):
        if p not in sys.path:
            sys.path.insert(0, p)
    sys.modules.setdefault("rgcn.knowledge_graph", types.ModuleType("rgcn.knowledge_graph"))
    U, M = importlib.import_module("rgcn.utils"), importlib.import_module("src.rrgcn")
    s = open(os.path.join(repo, "src", "rrgcn.py"), encoding="utf-8").read()
    if s.count(RG_LOOP) != 1:
        raise RuntimeError("rrgcn.py differs from the expected version")
    F = types.ModuleType("rrgcn_fast"); exec(compile(s.replace(RG_LOOP, "            x_input = x_input.index_add(0, g.r_id, temp_e * g.r_w)\n"), "rrgcn_fast.py", "exec"), F.__dict__)
    return U, M, F


def word_graph(path):
    """ent2word.py: an entity 'A (B)' is linked to the words A and B, any other entity to its own name."""
    names = []
    for i, l in enumerate(open(path, encoding="utf-8")):
        w = l.strip().split("\t")
        if int(w[1]) != i:
            raise RuntimeError(f"{path}: line {i} holds id {w[1]}")
        names.append(w[0])
    T = []
    for i, e in enumerate(names):
        if "(" in e and ")" in e:
            a, b = e.find("("), e.find(")"); T += [(i, 0, e[:a].strip()), (i, 1, e[a + 1:b])]
        else:
            T.append((i, 2, e))
    W = {w: k for k, w in enumerate(sorted({t[2] for t in T}))}
    return np.array([(i, r, W[w]) for i, r, w in T], dtype=np.int64), len(W)


class REGCNRun:
    def __init__(self, repo, shims, data_dir, seed, device, log, fast=True):
        import torch
        self.dev = torch.device(device); self.cuda = device != "cpu"; self.k = HISTORY[os.path.basename(data_dir)]
        rd = lambda f: np.loadtxt(os.path.join(data_dir, f), dtype=np.int64)[:, :4]
        self.NE, self.NR = (int(x) for x in open(os.path.join(data_dir, "stat.txt")).read().split()[:2])
        x = np.concatenate([rd(f + ".txt") for f in ("train", "valid", "test")]); self.times = np.unique(x[:, 3]); n = len(self.times)
        self.days = [x[x[:, 3] == t] for t in self.times]
        a, b = int(n * 0.5), int(n * (0.5 + 0.2)); self.part = dict(train=range(a), valid=range(a, b), test=range(b, n - 2))   # TransFIR's main.py
        d = int(os.environ.get("RG_TEST_DAYS", "0"))   # offline test hook only
        if d:
            self.part = {k: list(v)[:d if k == "train" else 2] for k, v in self.part.items()}
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if self.cuda:
            torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic = True
        self.U, M, F = rg_modules(repo, shims); T, nw = word_graph(os.path.join(data_dir, "entity2id.txt")); T = T.copy(); T[:, 2] += self.NE
        g = 0 if self.cuda else "cpu"
        self.model = (F if fast else M).RecurrentRGCN("convtranse", "uvrgcn", self.NE, self.NR, 3, nw, 200, "sub", sequence_len=self.k, num_bases=100, num_basis=100, num_hidden_layers=2,
            dropout=0.2, self_loop=True, skip_connect=False, layer_norm=True, input_dropout=0.2, hidden_dropout=0.2, feat_dropout=0.2, aggregation="none", weight=0.5, discount=1,
            angle=10, use_static=True, entity_prediction=True, relation_prediction=True, use_cuda=self.cuda, gpu=g, analysis=False).to(self.dev)
        self.static = self.U.build_sub_graph(self.NE + nw, 3, T, self.cuda, g); self.g, self.G = g, {}
        self.opt = torch.optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-5)

    def graph(self, d):
        import torch
        if d not in self.G:
            g = self.U.build_sub_graph(self.NE, self.NR, self.days[d][:, :3], self.cuda, self.g).to(self.dev); L = np.array([b - a for a, b in g.r_len])
            g.r_id = torch.from_numpy(np.repeat(np.asarray(g.uniq_r), L)).long().to(self.dev); g.r_w = torch.from_numpy(np.repeat(1.0 / L, L)).float()[:, None].to(self.dev)
            g.r_to_e = torch.as_tensor(np.asarray(g.r_to_e)).long().to(self.dev); self.G[d] = g
        return self.G[d]

    def history(self, d):
        return [self.graph(k) for k in range(max(0, d - self.k), d)]

    def facts(self, d):
        import torch
        return torch.from_numpy(self.days[d][:, :3].copy()).to(self.dev)

    def losses(self, d):
        e, r, s = self.model.get_loss(self.history(d), self.facts(d), self.static, self.cuda)
        return 0.7 * e + 0.3 * r + s

    def train_step(self, d):
        import torch
        l = self.losses(d); l.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0); self.opt.step(); self.opt.zero_grad(); return l.item()

    def new_entity(self, split):
        """TransFIR's utils.get_emerging_index: rows with an entity not seen on any earlier day."""
        known = {int(v) for k in range(self.part[split][0]) for v in np.unique(self.days[k][:, [0, 2]])}; out = {}
        for d in self.part[split]:
            a = self.days[d]; out[d] = np.array([h not in known or o not in known for h, o in a[:, [0, 2]].tolist()]); known |= set(a[:, [0, 2]].ravel().tolist())
        return out

    def scores(self, d, f=None):
        q, s, _ = self.model.predict(self.history(d), self.NR, self.static, self.facts(d) if f is None else f, self.cuda); return q, s

    def evaluate(self, split):
        import torch
        self.model.eval(); rk, qs, new = [], [], []; fresh = self.new_entity(split)
        for d in self.part[split]:   # both directions at once, objects first, the order of the TransFIR runs
            q, s = self.scores(d); s = s.double()
            if not torch.isfinite(s).all():
                raise RuntimeError("RE-GCN: non-finite scores")
            t = s.gather(1, q[:, 2:3]); rk.append((1 + (s > t).sum(1) + ((s == t).sum(1) - 1) / 2).cpu().numpy())
            qs.append(np.c_[q.cpu().numpy(), np.full(len(q), d - self.part[split][0])]); new.append(np.tile(fresh[d], 2))
        rk, qs, new = (np.concatenate(v) for v in (rk, qs, new))
        f = lambda v: dict(half_mrr=float((1 / v).mean()), h1=float((v <= 1).mean()), h3=float((v <= 3).mean()), h10=float((v <= 10).mean()), n=len(v))
        return dict(f(rk), new=f(rk[new])), dict(rank=rk.astype(np.float32), question=qs, new=new)

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}


def regcn_preflight(repo, shims, data_dir, log, device):
    """Before training: (1) loss and scores equal those of the untouched model; (2) a score does not depend on the other questions of the day;
    (3) answers are never read; (4) one step changes the weights; then memory and time are measured."""
    import torch
    A, B = (REGCNRun(repo, shims, data_dir, 0, device, log, fast=f) for f in (True, False)); B.model.load_state_dict(A.model.state_dict()); d = A.part["train"][min(40, len(A.part["train"]) - 1)]; out = {}
    for R in (A, B):   # random activations and dropout off, everything else in training mode
        R.model.train()
        for m in R.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.eval()
    F = torch.nn.functional; keep = F.rrelu; F.rrelu = lambda x, *a, **k: keep(x, training=False)
    for R in (A, B):
        for m in R.model.modules():
            if getattr(m, "activation", None) is keep:
                m.activation = F.rrelu
    try:
        with torch.no_grad():
            out["loss as theirs"] = abs(A.losses(d).item() - B.losses(d).item()); B.model.load_state_dict(A.model.state_dict())
    finally:
        F.rrelu = keep
        for R in (A, B):
            for m in R.model.modules():
                if hasattr(m, "activation") and m.activation is not None:
                    m.activation = keep
    A.model.eval(); B.model.eval(); f = A.facts(d); s, z = A.scores(d)[1], B.scores(d)[1]; top = s.abs().max().item(); out["scores as theirs"] = (s - z).abs().max().item() / top
    out["others matter"] = (A.scores(d, f[:5])[1][:5] - s[:5]).abs().max().item() / top
    g = f.clone(); g[:, 2] = g[torch.randperm(len(g), device=g.device), 2]; out["answers matter"] = (A.scores(d, g)[1][:len(g)] - s[:len(g)]).abs().max().item() / top
    if out["loss as theirs"] > 1e-2 or out["scores as theirs"] > 1e-4 or out["others matter"] > 1e-4 or out["answers matter"] > 1e-6:
        raise RuntimeError(f"RE-GCN preflight: {out}")
    log(f"    preflight RE-GCN {os.path.basename(data_dir)}: OK. {out}; {A.NE} entities, days {[len(A.part[k]) for k in ('train', 'valid', 'test')]}, new-entity rows in test {sum(int(v.sum()) for v in A.new_entity('test').values())}")
    del B; days = list(A.part["train"])[1:]; big = max(days, key=lambda k: sum(len(A.days[j]) for j in range(max(0, k - A.k), k + 1))); A.model.train(); w = A.model.w1.detach().clone(), A.model.dynamic_emb.detach().clone()
    if A.cuda:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    l = A.train_step(big)
    if not np.isfinite(l) or torch.equal(w[1], A.model.dynamic_emb):
        raise RuntimeError(f"RE-GCN preflight: the training step failed, loss {l}")
    pick = [days[int(i)] for i in np.linspace(0, len(days) - 1, 12 if A.cuda else 4)]
    for k in pick:
        A.history(k)
    t0 = time.time()
    for k in pick:
        A.train_step(k)
    sec = (time.time() - t0) / len(pick); A.model.eval(); t0 = time.time(); v = list(A.part["valid"])[:3]
    for k in v:
        A.scores(k)
    ev = (time.time() - t0) / len(v); gb = f"{torch.cuda.max_memory_allocated() / 1e9:.1f} of {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB GPU memory, " if A.cuda else ""
    log(f"    measured: {gb}{sec:.2f} s per training day, so about {(sec * len(days) + ev * len(A.part['valid'])) / 60:.1f} min per epoch with validation")


def run_regcn(repo, shims, data_dir, seed, log, ck, device, max_epochs=None):
    """main.py's loop: days in random order, one update per day, validation after every epoch. Stops after 11 epochs without a new best, then tests. Exact resume."""
    import torch
    R = REGCNRun(repo, shims, data_dir, seed, device, log); last = max_epochs or 500; tag = f"RE-GCN {os.path.basename(data_dir)} seed {seed}"; n = len(R.part["train"]); st = ck.load("regcn")
    if st is None:
        st = dict(epoch=0, pos=0, order=None, losses=[], best={"new": 0.0, "all": 0.0}, best_epoch={"new": -1, "all": -1}, best_state={}, bad=0, hist=[], stop=False, sec=0.0); log(f"    {tag}: fresh start")
    else:
        R.model.load_state_dict(st["now"]); R.opt.load_state_dict(st["opt"]); random.setstate(st["py"]); np.random.set_state(st["np"]); torch.set_rng_state(st["torch"])
        if st["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda"])
        log(f"    {tag}: resumed at epoch {st['epoch']}, day {st['pos']}")

    def save():
        st.update(now=R.state(), opt=R.opt.state_dict(), py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        ck.save("regcn", st)

    while not st["stop"] and st["epoch"] < last:
        t0 = time.time(); R.model.train()
        if st["order"] is None:
            st["order"] = list(range(n)); random.shuffle(st["order"])
        while st["pos"] < n:
            k = R.part["train"][st["order"][st["pos"]]]
            if k > 0:   # the first day has no history, as in their loop
                st["losses"].append(R.train_step(k))
            st["pos"] += 1
            if ck.due("regcn"):
                st["sec"] += time.time() - t0; t0 = time.time(); save()
        ep, v = st["epoch"], R.evaluate("valid")[0]; loss = float(np.mean(st["losses"])); x = dict(new=v["new"]["half_mrr"], all=v["half_mrr"])
        if not np.isfinite(loss):
            raise RuntimeError(f"{tag}: loss {loss} at epoch {ep}")
        for c in x:
            if x[c] > st["best"][c]:
                st["best"][c], st["best_epoch"][c], st["best_state"][c] = x[c], ep, R.state()
        st["bad"] = ep - st["best_epoch"]["new"]; st["stop"] = st["bad"] > PATIENCE; mins = (st["sec"] + time.time() - t0) / 60; st["hist"].append(dict(epoch=ep, loss=loss, valid=v, min=mins))
        log(f"    {tag} epoch {ep}: loss {loss:.4f}, valid MRR new entities {100 * x['new']:.2f}, all {100 * x['all']:.2f}, best new {100 * st['best']['new']:.2f} at epoch {st['best_epoch']['new']}, measured {mins:.1f} min")
        st.update(epoch=ep + 1, pos=0, order=None, losses=[], sec=0.0)
        if ck.due("regcn") or st["stop"] or st["epoch"] == last:
            save()
    T, D = {}, {}
    for c, name in (("new", "test"), ("all", "testall")):
        if c not in st["best_state"]:
            raise RuntimeError(f"{tag}: no validated epoch")
        R.model.load_state_dict(st["best_state"][c]); T[name], D[name] = R.evaluate("test")
    D["testall"] = dict(rank=D["testall"]["rank"])
    log(f"    {tag}: test MRR on new entities {100 * T['test']['new']['half_mrr']:.2f} ({T['test']['new']['n']} questions), all {100 * T['test']['half_mrr']:.2f}; at their own epoch choice {100 * T['testall']['new']['half_mrr']:.2f}")
    return dict(seed=seed, best_epoch=st["best_epoch"]["new"], best_epoch_all=st["best_epoch"]["all"], valid=st["best"], epochs=st["epoch"], history=st["hist"], test=T["test"], test_own_choice=T["testall"]), D
