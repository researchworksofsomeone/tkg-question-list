# -------------------------------------------------------------------------------------------------- CognTKE as a cell
# Runs the official CognTKE code (github.com/WeiChen3690/CognTKE, pinned commit) with the command its README gives
# (--n_layer 3 --window_size 15 --model_name TRED_GNN --batch_size 128 --train_mode half; 20 epochs), on the data the
# release ships (byte-identical to the RE-GCN splits we use). Adapters, none of which changes the model, the training or
# the evaluation:
#  (1) a plain-PyTorch stand-in for torch_scatter.scatter (sum), which has no wheels for recent PyTorch;
#  (2) the port fix the release needs to start (README model name TRED_GNN, class in the code TRED_GNN20);
#  (3) exact resume (model, optimiser, loss scaler, position inside the epoch, history, every random state);
#  (4) seeds: the release sets none, so the run's seed is applied to python, numpy and torch before anything is built;
#  (6) optional score dump (dump_cb): at every new best validation epoch, the top-K entities and scores of every
#      valid and test question, with the question itself, for the offline ours + CognTKE analysis.
#  (5) a second, tie-aware rank computed from the same scores next to the authors' own. Their cal_ranks breaks ties
#      by entity id (scipy 'ordinal'); every entity outside the searched subgraph scores exactly 0, so ties are common.
#      Both numbers are reported; ours counts ties as half (the convention we use for every method).
# Reported test number (their protocol): test MRR at the epoch with the best validation MRR (their process_results).
COGN_URL = "https://github.com/WeiChen3690/CognTKE.git"
COGN_COMMIT = "4f30966ec2c4775bad0a9addee6e22bdd1118452"
COGN_ARGS = dict(n_layer=3, window_size=15, model_name="TRED_GNN", batch_size=128, train_mode="half")
COGN_PORT_FIXES = [
    "models/TRED_GNN.py: the README runs --model_name TRED_GNN, but the file defines only TRED_GNN20, so load_model "
    "raises AttributeError; the alias TRED_GNN = TRED_GNN20 is appended (the model the half-precision trainer is written for)",
]
_CT_SCATTER = """

def scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
    if reduce not in ("sum", "add"):
        raise NotImplementedError(f"scatter stand-in supports reduce='sum' only, got {reduce!r}")
    return scatter_sum(src, index, dim=dim, out=out, dim_size=dim_size)
"""


def fetch_cogn(root, log, url=None):
    repo = os.path.join(root, "CognTKE")
    if not os.path.exists(os.path.join(repo, ".cogn_port_ok")):
        shutil.rmtree(repo, ignore_errors=True)
        tmp = repo + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", url or COGN_URL, tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "-q", COGN_COMMIT], check=True)
        p = os.path.join(tmp, "models", "TRED_GNN.py")
        text = open(p, encoding="utf-8").read()
        if text.count("class TRED_GNN20(nn.Module):\n") != 1 or "\nTRED_GNN = " in text:
            raise RuntimeError("CognTKE port fix: models/TRED_GNN.py is not the file this notebook was written for")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text.rstrip("\n") + "\n\n\nTRED_GNN = TRED_GNN20   # port fix: the README's model name\n")
        log(f"    CognTKE fix: {COGN_PORT_FIXES[0]}")
        import zipfile
        with zipfile.ZipFile(os.path.join(tmp, "data.zip")) as z:
            z.extractall(tmp)
        with open(os.path.join(tmp, ".cogn_port_ok"), "w") as fh:
            fh.write(COGN_COMMIT + "\n")
        os.replace(tmp, repo)
    log(f"CognTKE code at {repo} (commit {COGN_COMMIT[:7]}, data unpacked)")
    return repo


def write_cogn_shims(root):
    d = os.path.join(root, "shims_cogn")
    for rel, src in FD_SHIMS.items():
        if rel.startswith("torch_scatter"):
            src = src + _CT_SCATTER
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(src)
    if not __import__("torch").cuda.is_available():   # CPU test only: their trainer logs `nvidia-smi` every epoch
        b = os.path.join(d, "bin")
        os.makedirs(b, exist_ok=True)
        with open(os.path.join(b, "nvidia-smi"), "w") as fh:
            fh.write("#!/bin/sh\necho 'no GPU (CPU test)'\n")
        os.chmod(os.path.join(b, "nvidia-smi"), 0o755)
        os.environ["PATH"] = b + os.pathsep + os.environ.get("PATH", "")
    return d


# Exact resume inside HalfTrainer.train_epoch (text patches, each must match exactly once in the class's source).
_CT_PATCHES = [
    ("        for time_stamp in tqdm(range(self.n_layer, self.data.time_length_train), file=sys.stdout, disable=self.opts.disable_bar):\n",
     "        _ts0, counter = _CT_RESUME.mid_epoch(self, counter)\n"
     "        for time_stamp in tqdm(range(max(self.n_layer, _ts0), self.data.time_length_train), file=sys.stdout, disable=self.opts.disable_bar):\n"),
    ("                    para.data.copy_(para_data)\n        counter[1]=counter[1]/counter[0]\n",
     "                    para.data.copy_(para_data)\n"
     "            _CT_RESUME.maybe_save(self, time_stamp + 1, counter)\n"
     "        counter[1]=counter[1]/counter[0]\n"),
]


class CTResume:
    """'ct_state' in the bucket: everything needed to continue exactly, saved after every epoch and every
    `every_min` minutes inside an epoch (between time steps)."""

    def __init__(self, ck, log, every_min=10):
        self.ck, self.log, self.every, self.t_last, self.mid = ck, log, every_min * 60, time.time(), None

    @staticmethod
    def _rng():
        import torch
        return dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

    @staticmethod
    def _set_rng(r):
        import torch
        random.setstate(r["py"]); np.random.set_state(r["np"]); torch.set_rng_state(r["torch"])
        if r.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(r["cuda"])

    def _state(self, T, pos=None, counter=None):
        return dict(model={k: v.detach().cpu() for k, v in T.tred_gnn.state_dict().items()},
                    opt=T.optimizer.state_dict(), scaler=T.scalar.state_dict(), now_epoch=T.now_epoch,
                    best_mrr=T.best_mrr, best_result=dict(T.best_result), train_history=list(T.train_history),
                    loss_history=list(T.loss_history), pos=pos, counter=None if counter is None else list(counter),
                    rng=self._rng())

    def restore(self, T):
        """Returns the number of finished epochs (0 for a fresh run)."""
        st = None if self.ck is None else self.ck.load("ct_state")
        if st is None:
            return 0
        T.tred_gnn.load_state_dict(st["model"]); T.optimizer.load_state_dict(st["opt"]); T.scalar.load_state_dict(st["scaler"])
        T.best_mrr, T.best_result = st["best_mrr"], st["best_result"]
        T.train_history, T.loss_history = st["train_history"], st["loss_history"]
        if st["pos"] is not None:   # inside an epoch: train_epoch increments now_epoch first
            T.now_epoch = st["now_epoch"] - 1
            self.mid = st
            self.log(f"    CognTKE: resumed inside epoch {st['now_epoch']} at time step {st['pos']}")
            return st["now_epoch"] - 1
        T.now_epoch = st["now_epoch"]
        self._set_rng(st["rng"])
        self.log(f"    CognTKE: resumed after epoch {st['now_epoch']}")
        return st["now_epoch"]

    def mid_epoch(self, T, counter):
        st = self.mid
        if st is not None and st["now_epoch"] == T.now_epoch:
            self.mid = None
            self._set_rng(st["rng"])
            return st["pos"], np.array(st["counter"])
        _n = int(os.environ.get("EV_SMOKE_STEPS", "0"))   # offline test hook only (the last N time steps); never set on molab
        return (max(0, T.data.time_length_train - _n) if _n else 0), counter

    def maybe_save(self, T, pos, counter):
        if self.ck is None or time.time() - self.t_last < self.every:
            return
        self.ck.save("ct_state", self._state(T, pos, counter))
        self.t_last = time.time()

    def end_epoch(self, T):
        if self.ck is None:
            return
        self.ck.save("ct_state", self._state(T))
        self.t_last = time.time()


def _load_cogn(repo, resume):
    """Import the release's modules from `repo` and build HalfTrainer with the resume patches."""
    for m in [k for k in list(sys.modules) if k in ("utils", "base_model", "models") or k.startswith("models.")]:
        del sys.modules[m]   # a previous dataset's run in this kernel: start from the release's files again
    import importlib
    base = importlib.import_module("base_model")
    text = open(os.path.join(repo, "base_model.py"), encoding="utf-8").read()
    i, j = text.index("class HalfTrainer(Trainer):"), text.index("trainer_dict = {")
    cls = text[i:j]
    for a, b in _CT_PATCHES:
        n = cls.count(a)
        if n != 1:
            raise RuntimeError(f"CognTKE patch site found {n} times in HalfTrainer (expected 1): {a.strip()[:60]!r}")
        cls = cls.replace(a, b)
    ns = dict(base.__dict__)
    ns["_CT_RESUME"] = resume
    exec(compile("\n" * text[:i].count("\n") + cls, os.path.join(repo, "base_model.py"), "exec"), ns)
    return base, ns["HalfTrainer"]


def cogn_preflight(repo, shims, ds, log):
    d = os.path.join(repo, "data", ds)
    need = [os.path.join(repo, f) for f in ("main.py", "base_model.py", "utils.py", "models/TRED_GNN.py", "models/layers.py")]
    need += [os.path.join(d, f) for f in ("train.txt", "valid.txt", "test.txt", "entity2id.txt", "relation2id.txt")]
    miss = [p for p in need if not os.path.isfile(p) or os.path.getsize(p) == 0]
    if miss:
        raise RuntimeError(f"CognTKE preflight for {ds}: missing or empty files: {miss}")
    import torch, warnings
    # The release indexes with a list of index tensors (x[[rows, cols]]), which PyTorch has deprecated; if this
    # PyTorch reads it differently from the old meaning x[rows, cols], the scores would be silently wrong. Check it.
    _x = torch.arange(12.).view(3, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _ok = torch.equal(_x[[torch.tensor([0, 2]), torch.tensor([1, 3])]], torch.tensor([1., 11.]))
        except Exception:   # noqa: BLE001
            _ok = False
    if not _ok:
        raise RuntimeError(f"PyTorch {torch.__version__} no longer reads x[[rows, cols]] as x[rows, cols]; CognTKE's "
                           "code (TRED_GNN.py line 68, base_model.py line 206) would compute wrong scores with it")
    for p in (shims, repo):
        if p not in sys.path:
            sys.path.insert(0, p)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        base, HT = _load_cogn(repo, CTResume(None, log))
        import models
        models.load_model(COGN_ARGS["model_name"])
        import utils
        dl = utils.Dataloader(f"./data/{ds}/")
        dl.load_tkg()
    finally:
        os.chdir(cwd)
    log(f"    preflight CognTKE {ds}: OK ({dl.num_entity} entities, {dl.num_relation} relations, "
        f"{dl.time_length_train}/{dl.time_length_valid}/{dl.time_length_test} train/valid/test time steps)")


def _avg_tie_ranks(scores, labels, filters):
    """Time-aware filtered rank with ties counted as half, from the same scores the authors rank."""
    s = np.asarray(scores, np.float64)
    other = np.asarray(filters) > 0
    other[np.arange(len(labels)), labels] = False
    s = np.where(other, -np.inf, s)
    true = s[np.arange(len(labels)), labels][:, None]
    gt = (s > true).sum(1); eq = (s == true).sum(1) - 1
    return 1.0 + gt + eq / 2.0, eq


def run_cogn(repo, shims, ds, epochs, seed, log, ck=None, every_min=10, dump_cb=None, dump_k=100):
    """Train CognTKE with the README command for `ds`, resumable. Returns (per-epoch history, best-epoch summary)."""
    for p in (shims, repo):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    if not torch.cuda.is_available():   # CPU test only: the release calls .cuda() unconditionally
        torch.Tensor.cuda = lambda self, *a, **k: self
        torch.nn.Module.cuda = lambda self, *a, **k: self
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    resume = CTResume(ck, log, every_min)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        base, HT = _load_cogn(repo, resume)
        import utils
        orig = utils.cal_ranks
        acc = dict(r=[], eq=[], top=[], sc=[], lab=[], ra=[])

        def _cal_ranks(scores, labels, filters):
            r, eq = _avg_tie_ranks(scores, labels, filters)
            acc["r"].append(r); acc["eq"].append(eq)
            rk = orig(scores, labels, filters)
            if dump_cb is not None:   # top-K of the raw scores (unfiltered), best first
                s = np.asarray(scores, np.float32)
                k = min(dump_k, s.shape[1])
                part = np.argpartition(-s, k - 1, axis=1)[:, :k]
                ps = np.take_along_axis(s, part, 1)
                o = np.argsort(-ps, axis=1, kind="stable")
                acc["top"].append(np.take_along_axis(part, o, 1).astype(np.int32))
                acc["sc"].append(np.take_along_axis(ps, o, 1))
                acc["lab"].append(np.asarray(labels, np.int64)); acc["ra"].append(np.asarray(rk, np.float64))
            return rk
        utils.cal_ranks = _cal_ranks
        opts = utils.EnhancedDict(dict(COGN_ARGS, dataset=ds, epochs=epochs, gpu=0, tag="", single_timestamp_layer_numbers=2,
                                       gnn_mode="unique", time_mode="embedding", hidden_dim=64, max_global_window_size=5000,
                                       lr=0.005, attention_dim=5, act="idd", lamb=0.00012, dropout=0.25, time_dim=16))
        opts.path = f"./data/{ds}/"           # as main.py does
        opts.disable_bar = True
        opts.tag = f"L{opts.n_layer}" + opts.tag
        utils.gpu_setting(opts.get("gpu", -1))
        T = HT(opts)
        ev_orig = T.evaluate

        def _evaluate(data_eval="valid"):
            for _k in acc:
                acc[_k] = []
            out = ev_orig(data_eval=data_eval)
            r = np.concatenate(acc["r"]); eq = np.concatenate(acc["eq"])
            if dump_cb is not None:   # the questions, in the order their evaluate_base visits them (single-step mode)
                Dd = T.data
                a = Dd.time_length_train if data_eval == "valid" else Dd.time_length_train + Dd.time_length_valid
                b = a + Dd.time_length_valid if data_eval == "valid" else Dd.time_length
                id2t = {v: k for k, v in Dd.time2id.items()}
                q = np.concatenate([np.column_stack([Dd.data_splited[t], np.full(len(Dd.data_splited[t]), int(id2t[t]))])
                                    for t in range(a, b)]).astype(np.int64)
                lab = np.concatenate(acc["lab"])
                if len(q) != len(lab) or not np.array_equal(q[:, 2], lab):
                    raise RuntimeError(f"CognTKE dump: the {data_eval} questions do not line up with the evaluated batches "
                                       f"({len(q)} questions, {len(lab)} ranks)")
                T._dump[data_eval] = dict(query=q, top_idx=np.concatenate(acc["top"]), top_score=np.concatenate(acc["sc"]),
                                          rank_authors=np.concatenate(acc["ra"]), rank_ties_half=r)
            T._ours[data_eval] = dict(MRR=float(np.mean(1.0 / r)), hits1=float(np.mean(r <= 1)), hits3=float(np.mean(r <= 3)),
                                      hits10=float(np.mean(r <= 10)), tied_share=float(np.mean(eq > 0)), n=int(len(r)))
            return out
        T._ours, T._dump = {}, {}
        T.evaluate = _evaluate
        done = resume.restore(T)
        t0 = time.time()
        for _ in range(done, epochs):
            T.train_epoch()
            T.train_history[-1]["ties_half"] = dict(T._ours)
            if dump_cb is not None:   # a new best validation epoch (first one on ties, as their process_results picks)
                _prev = [x["v_mrr"] for x in T.train_history[:-1]]
                if not _prev or T.train_history[-1]["v_mrr"] > max(_prev):
                    dump_cb(int(T.train_history[-1]["epoch"]), T._dump)   # before end_epoch: a crash in between redoes the epoch
            T._dump = {}
            resume.end_epoch(T)
            h = T.train_history[-1]
            log(f"    CognTKE {ds} epoch {h['epoch']}: valid MRR {h['v_mrr']:.4f} (ties half {T._ours['valid']['MRR']:.4f}), "
                f"test {h['t_mrr']:.4f} (ties half {T._ours['test']['MRR']:.4f}), {(h['time_train'] + h['time_valid']) / 60:.1f} min")
        utils.cal_ranks = orig
    finally:
        os.chdir(cwd)
    H = T.train_history
    best = max(H, key=lambda x: x["v_mrr"])     # their process_results: the epoch with the best validation MRR
    best_h = max(H, key=lambda x: x["ties_half"]["valid"]["MRR"])
    summ = dict(best_epoch=int(best["epoch"]), valid=dict(MRR=float(best["v_mrr"]), hits1=float(best["v_h1"]),
                hits3=float(best["v_h3"]), hits10=float(best["v_h10"])),
                test=dict(MRR=float(best["t_mrr"]), hits1=float(best["t_h1"]), hits3=float(best["t_h3"]), hits10=float(best["t_h10"])),
                ties_half=dict(best_epoch=int(best_h["epoch"]), valid=best_h["ties_half"]["valid"], test=best_h["ties_half"]["test"]),
                epochs=len(H), session_min=(time.time() - t0) / 60)
    log(f"    CognTKE {ds}: test MRR {summ['test']['MRR']:.4f} (authors' ranking, best epoch {summ['best_epoch']}), "
        f"{summ['ties_half']['test']['MRR']:.4f} with ties counted half")
    return H, summ
