# ------------------------------------------------------------------------------------------------- DyHist
# Runs the official DyHist code (Findings of EMNLP 2026, github.com/PANPANKK/DyHist, pinned commit) with its released
# ICEWS14 settings, twice:
#   released : their code path. For each day and direction the model receives every question of that day.
#   strict   : same layers, loss and schedule, but a question sees only itself. Candidates get the zero gate that their code
#              gives to an entity that is not asked about; the subject row of a question is recomputed with the gate of its
#              own (subject, relation); the global graph holds all past facts; three pooled inputs (snapshot scores, window
#              policy features) get a fixed list instead of the day's: every entity with the mean relation, every relation once.
# Authors' code, unchanged: model classes, layers, decoder, losses, graph builder, argument parser and released settings.
# Added here: seeds, exact resume, ties counted half, a plain-PyTorch stand-in for the few DGL calls, in-memory history graphs
# (their repository ships none; both directions use the question's own subjects, as their test code does), and a history prior
# without the Python loop over questions (checked equal to theirs in preflight).
import os, sys, re, math, time, random, shlex, shutil, argparse, subprocess
import numpy as np

DYHIST_URL = "https://github.com/PANPANKK/DyHist.git"
DYHIST_COMMIT = "614650d1402833dbc6897d98492abcd124853f70"


def fetch_dyhist(root, logcl_repo, log, ds_list=("ICEWS14",)):
    repo = os.path.join(root, "DyHist")
    if not os.path.exists(os.path.join(repo, "src", "main.py")):
        tmp = repo + ".tmp"
        shutil.rmtree(repo, ignore_errors=True); shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", DYHIST_URL, tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "-q", DYHIST_COMMIT], check=True)
        os.replace(tmp, repo)
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != DYHIST_COMMIT:
        raise RuntimeError(f"DyHist checkout is at {head}, expected {DYHIST_COMMIT}")
    for ds in ds_list:
        a, d = (os.path.join(x, "data", ds) for x in (logcl_repo, repo)); os.makedirs(d, exist_ok=True)
        for f in ("train.txt", "valid.txt", "test.txt", "stat.txt", "entity2id.txt", "relation2id.txt", "e-w-graph.txt", "valid_filter.txt", "test_filter.txt"):
            if os.path.exists(os.path.join(a, f)):
                shutil.copyfile(os.path.join(a, f), os.path.join(d, f))
    log(f"DyHist code at {repo} (commit {DYHIST_COMMIT[:10]})")
    return repo


def dyhist_args(repo, ds):
    """Their parser, copied at run time from their main.py, applied to their released ICEWS14 settings and train.sh."""
    src = open(os.path.join(repo, "src", "main.py"), encoding="utf-8").read()
    i, j = src.index("    parser = argparse.ArgumentParser("), src.index("    args = parser.parse_args()")
    ns = {"argparse": argparse}
    exec(compile("\n".join(l[4:] for l in src[i:j].splitlines()), "dyhist_parser", "exec"), ns)
    cfg = re.sub(r"#.*", "", open(os.path.join(repo, "configs", "dyhist_icews14_5403.sh"), encoding="utf-8").read())
    cfg = shlex.split(cfg.replace("COMMON_ARGS=(", "").replace("METHOD_ARGS=(", "").replace(")", ""))
    cfg = [w for w in cfg if w != "--query-time-emb"]   # their parser has no such flag; its default is already on
    return ns["parser"].parse_args(["-d", ds, "--gpu", "0", "--lr", "0.001", "--n-epochs", "80", "--early-stop-patience", "8",
                                    "--evaluate-every", "1"] + cfg)


def fast_prior(triples, g_list, cfg, **k):
    import torch
    if not (cfg.history_mask_mode == "dynamic-frequency" and cfg.history_mask_alpha > 0 and cfg.history_prior_topk <= 0
            and not cfg.history_surge_recent_only):
        raise RuntimeError("fast_prior: a setting other than the released one")
    if not g_list:
        return None
    dev, R2 = triples.device, 2 * cfg.num_rels
    uk, back = torch.unique(triples[:, 0] * R2 + triples[:, 1], return_inverse=True)
    dec, rec, lon = (torch.zeros(len(uk), cfg.num_ents, device=dev) for _ in range(3))
    rw = min(cfg.history_dynamic_window, len(g_list)); lw = max(1, len(g_list) - rw)
    for i, g in enumerate(g_list):
        s, d = g.edges(order="eid"); s, d = s.to(dev), d.to(dev)
        e = s * R2 + g.edata["type"].to(dev)
        j = torch.searchsorted(uk, e).clamp(max=len(uk) - 1); ok = uk[j] == e
        j, d = j[ok], d[ok]; lag = max(1, len(g_list) - i); one = torch.ones(len(j), device=dev)
        dec.index_put_((j, d), one * math.exp(-cfg.history_mask_decay * lag), accumulate=True)
        (rec if lag <= rw else lon).index_put_((j, d), one, accumulate=True)
    h = (torch.log1p(dec) + cfg.history_dynamic_trend_weight * torch.relu(rec / float(rw) - lon / float(lw)))[back]
    den = h.sum(1, keepdim=True); valid = den.squeeze(1) > 0
    if not valid.any():
        return None
    return h / den.clamp_min(1e-12), valid


class DyStrict:
    def __init__(self, m, NE, NR):
        import torch
        self.m, self.NE, self.NR = m, NE, NR
        names = ("forward", "_apply_rhs_screen", "_set_query_relation_context", "_build_local_history_summary",
                 "_semantic_window_reorder", "_apply_fast_slow_fusion")
        self.o = {k: getattr(m, k) for k in names}
        self.dec = m.decoder_ob.forward
        m.forward, m._apply_rhs_screen, m._descriptor_query_mask = self.forward, self.rhs, lambda q: self.fixed
        m._set_query_relation_context = lambda r: self.o["_set_query_relation_context"](m.emb_rel)
        m._build_local_history_summary, m._semantic_window_reorder = self.summary, self.reorder
        m._apply_fast_slow_fusion = lambda h, hs: self.o["_apply_fast_slow_fusion"](h, [torch.cat([x, x[self.us]]) for x in hs])
        m.decoder_ob.forward = self.decode

    def set(self, trip):
        import torch
        R2 = 2 * self.NR
        uq, self.back = torch.unique(trip[:, 0] * R2 + trip[:, 1], return_inverse=True)
        self.us, self.ur = torch.div(uq, R2, rounding_mode="floor"), uq % R2

    def rhs(self, his, q):
        self.raw = his
        return self.o["_apply_rhs_screen"](his, q)

    def forward(self, g, t, q, gl, st, cuda):
        import torch
        import torch.nn.functional as F
        m = self.m; base = m._current_query_entity_emb(t)
        self.own = m._build_query_embedding(base[self.us], m.emb_rel[self.ur])
        self.fixed = m._build_query_embedding(base, m.emb_rel.mean(0, keepdim=True).expand(self.NE, -1))
        self.seen = []
        hook = m.w2.register_forward_pre_hook(lambda mod, i: self.seen.append(i[0]))
        try:
            h, s, r, his, hr, a, b = self.o["forward"](g, t, torch.zeros_like(q), gl, st, cuda)
        finally:
            hook.remove()
        x = self.o["_apply_rhs_screen"](self.raw[self.us], self.own)
        x = F.normalize(F.softmax(m.w5(self.own + x), 1) * x)
        return h, s, r, torch.cat([his, x]), hr, a, b

    def summary(self, att, sc, hs):
        import torch
        import torch.nn.functional as F
        cur = self.seen[:len(hs)]
        assert len(self.seen) == len(att) == len(hs)
        own = [F.softmax(self.m.w2(self.own + c[self.us]), 1) * h[self.us] for c, h in zip(cur, hs)]
        return self.o["_build_local_history_summary"]([torch.cat([a[0], b]).unsqueeze(0) for a, b in zip(att, own)], sc,
                                                      [torch.cat([h, h[self.us]]) for h in hs])

    def reorder(self, att, sc, hs):
        i, s, _ = self.o["_semantic_window_reorder"](list(range(len(att))), sc, [h[:self.NE] for h in hs])
        return [att[j] for j in i], s, [hs[j] for j in i]

    def decode(self, emb, rel, trip, his, *a, **k):
        t = trip.clone(); t[:, 0] = self.NE + self.back
        x, c = self.dec(emb, rel, t, his, *a, **k)
        return x[:, :self.NE], c


class DyHistRun:
    def __init__(self, repo, shims, ds, seed, device, arm, log):
        import torch
        assert arm in ("released", "strict"), arm
        self.arm, self.log, self.repo = arm, log, repo
        for p in (repo, shims):
            if p not in sys.path:
                sys.path.insert(0, p)
        cwd = os.getcwd(); os.chdir(repo)
        try:
            import dgl
            dgl.DGLGraph.edges = lambda g, form="uv", order=None: (g._src, g._dst)   # DGL returns edges in insertion order
            from rgcn import utils
            from rgcn.knowledge_graph import _read_triplets_as_list
            from src.rrgcn import RecurrentRGCN
            import src.modules.history_prior as HP
            if not hasattr(HP, "their_prior"):
                HP.their_prior = HP.build_history_mask_prob
            HP.build_history_mask_prob = fast_prior
            self.HP, self.u, a = HP, utils, dyhist_args(repo, ds)
            self.args = a; a.gpu = 0 if device == "cuda" else "cpu"
            self.dev = torch.device("cuda:0" if device == "cuda" else "cpu")
            data = utils.load_data(ds)
            self.train, self.valid, self.test = (utils.split_by_time(x) for x in (data.train, data.valid, data.test))
            self.NE, self.NR = data.num_nodes, data.num_rels
            days = int(os.environ.get("LCL_TEST_DAYS", "0"))   # offline test hook only: first days of each split
            ff = {k: os.path.join("data", ds, k + "_filter.txt") for k in ("valid", "test")}   # one-row data only: every true fact, dropped copies too
            self.ans = {k: utils.load_all_answers_for_time_filter(np.loadtxt(ff[k], dtype=np.int64) if os.path.exists(ff[k]) else x, self.NR, self.NE, False)
                        for k, x in (("valid", data.valid), ("test", data.test))}
            if [len(self.ans[k]) for k in ("valid", "test")] != [len(self.valid), len(self.test)]:
                raise RuntimeError("DyHist: the filter and the questions have different days")
            if days:
                self.train, self.valid, self.test = self.train[:days], self.valid[:2], self.test[:2]
            st = np.array(_read_triplets_as_list(f"./data/{ds}/e-w-graph.txt", {}, {}, load_time=False))
            nsr, nw = len(np.unique(st[:, 1])), len(np.unique(st[:, 2])); st[:, 2] += self.NE
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(seed); torch.cuda.set_device(0)
            src = open(os.path.join(repo, "src", "main.py"), encoding="utf-8").read()   # their constructor call, by text
            i = src.index("    model = RecurrentRGCN("); j = src.index("    if use_cuda:\n        torch.cuda.set_device", i)
            ns = dict(RecurrentRGCN=RecurrentRGCN, args=a, num_nodes=self.NE, num_rels=self.NR, num_static_rels=nsr, num_words=nw,
                      use_cuda=True, train_list=self.train, valid_list=self.valid, test_list=self.test)
            exec(compile("\n".join(l[4:] if l.startswith("    ") else l for l in src[i:j].splitlines()), "dyhist_model", "exec"), ns)
            self.model = ns["model"].to(self.dev)
            self.static = utils.build_sub_graph(nw + self.NE, nsr, st, True, a.gpu)
            self.opt = torch.optim.Adam(self.model.parameters(), lr=a.lr, weight_decay=1e-5)
        finally:
            os.chdir(cwd)
        self.all = self.train + self.valid + self.test
        self.past = PastFacts(self.train + self.valid, self.NE, self.NR)
        self.lookup = PastFacts(self.train, self.NE, self.NR)
        self.z = DyStrict(self.model, self.NE, self.NR) if arm == "strict" else None

    def directions(self, snap):
        a = snap[:, :3].astype(np.int64); b = a[:, [2, 1, 0]].copy(); b[:, 1] += self.NR
        return a, b

    def glist(self, snaps):
        return [self.u.build_sub_graph(self.NE, self.NR, g, True, self.args.gpu) for g in snaps]

    pairs = LogCLRun.pairs

    def graph(self, k, trip, lookup_days=None):
        """Facts before step k. Released: only those whose source is asked about, or is a past answer to an asked (s, r); at
        test time that lookup holds training facts only, as in their code."""
        a = self.past.before(k)
        if self.arm == "released":
            b = a if lookup_days is None else self.lookup.before(lookup_days); R2 = 2 * self.NR
            sr = np.unique(trip[:, 0] * R2 + trip[:, 1])
            a = a[np.isin(a[:, 0], np.union1d(b[np.isin(b[:, 0] * R2 + b[:, 1], sr), 2], trip[:, 0]))]
        return self.u.build_graph(self.NE, self.NR, a, True, self.args.gpu)

    def train_step(self, k):
        """main.py: one update per day on the sum of the two directions."""
        import torch
        gl, loss = self.glist(self.train[max(0, k - self.args.train_history_len):k]), 0
        for trip in self.directions(self.train[k]):
            t = torch.from_numpy(trip).to(self.dev)
            if self.z:
                self.z.set(t)
            e, _, s, c = self.model.get_loss(self.pairs(trip), self.graph(k, trip), k, gl, t, self.static, True)
            loss = loss + (e + s + c).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_norm)
        self.opt.step(); self.opt.zero_grad()
        return loss.item()

    def scores(self, trip, k, gl, abs_t, lookup_days=None):
        import torch
        t = torch.from_numpy(trip).to(self.dev)
        if self.z:
            self.z.set(t)
        return self.model.predict(self.pairs(trip), self.graph(k, trip, lookup_days), abs_t, gl, self.NR, self.static, t, True)[1]

    def evaluate(self, split):
        """main.py's test(): true history step by step. Both directions; ties counted half."""
        import torch
        ev, b = (self.valid, len(self.train)) if split == "valid" else (self.test, len(self.train) + len(self.valid))
        self.model.eval(); rk, qs = [], []
        with torch.no_grad():
            for ti, snap in enumerate(ev):
                gl = self.glist(self.all[max(0, b + ti - self.args.test_history_len):b + ti])
                for trip in self.directions(snap):
                    s = self.scores(trip, b, gl, b + ti, len(self.train)).double()
                    if not torch.isfinite(s).any():
                        raise RuntimeError("DyHist: non-finite scores")
                    t = torch.from_numpy(trip).to(self.dev); true = s.gather(1, t[:, 2:3]); s = s.clone()
                    ij = [(j, x) for j, (h, r, o) in enumerate(trip.tolist()) for x in self.ans[split][ti][h][r] if x != o]
                    if ij:
                        ij = torch.as_tensor(ij, device=self.dev); s[ij[:, 0], ij[:, 1]] = -float("inf")
                    rk.append((1 + (s > true).sum(1) + ((s == true).sum(1) - 1) / 2).cpu().numpy())
                    qs.append(np.c_[trip, np.full(len(trip), ti)])
        rk, qs = np.concatenate(rk), np.concatenate(qs); o = qs[:, 1] < self.NR
        return dict(half_mrr=float((1 / rk).mean()), object_mrr=float((1 / rk[o]).mean()), subject_mrr=float((1 / rk[~o]).mean()),
                    h1=float((rk <= 1).mean()), h3=float((rk <= 3).mean()), h10=float((rk <= 10).mean()), n=len(rk)), dict(rank=rk, question=qs)


def dyhist_preflight(repo, shims, ds, log, device):
    """Before training: (1) the history prior equals theirs; (2) strict scores of a question do not depend on the other questions of the
    day, released ones do; (3) one training step per arm is finite and changes the weights."""
    import torch
    R, S = (DyHistRun(repo, shims, ds, 0, device, a, log) for a in ("released", "strict"))
    S.model.load_state_dict(R.model.state_dict())
    k = min(40, len(R.train) - 1); trip = R.directions(R.train[k])[0]; gl = R.glist(R.train[max(0, k - 10):k]); got = []

    def both(t, g, c, **kw):
        a, b = R.HP.their_prior(t, g, c, **kw), fast_prior(t, g, c); got.append((a, b)); return b
    R.model.eval(); S.model.eval(); out = {}
    with torch.no_grad():
        R.HP.build_history_mask_prob = both
        try:
            full = R.scores(trip, k, gl, k).exp()
        finally:
            R.HP.build_history_mask_prob = fast_prior
        (p, v), (p2, v2) = got[0]
        out["prior"] = (p[v] - p2[v]).abs().max().item() if torch.equal(v, v2) else float("inf")
        for nm, X, f in (("released", R, full), ("strict", S, S.scores(trip, k, gl, k).exp())):
            one = torch.cat([X.scores(trip[j:j + 1], k, gl, k).exp() for j in range(5)])
            out[nm] = ((f[:5] - one).abs().max() / one.max()).item()
    if out["prior"] > 1e-5 or out["strict"] > 1e-3 or not out["released"] > 10 * out["strict"]:
        raise RuntimeError(f"DyHist preflight: {out}")
    for X in (R, S):
        X.model.train(); w = X.model.emb_rel.detach().clone(); out["loss " + X.arm] = X.train_step(min(5, len(X.train) - 1))
        if not np.isfinite(out["loss " + X.arm]) or torch.equal(w, X.model.emb_rel.detach()):
            raise RuntimeError(f"DyHist preflight: training step failed, {out}")
    log(f"    preflight DyHist {ds}: OK. {out}")
    n = np.array([len(x) for x in R.train]); big, mix = [int(k) for k in np.argsort(-n)[:2]], [int(k) for k in np.linspace(1, len(n) - 1, 8)]
    for X in (R, S):   # the two largest days fix the memory need; eight evenly spaced days give the time per epoch
        if device == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        for k in big:
            X.train_step(k)
        t0 = time.time()
        for k in mix:
            X.train_step(k)
        if device == "cuda":
            torch.cuda.synchronize()
        sec = (time.time() - t0) / len(mix)
        gb = f"{torch.cuda.max_memory_allocated() / 1e9:.1f} of {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB GPU memory, " if device == "cuda" else ""
        log(f"    measured, {X.arm}: {gb}{sec:.2f} s per training day, so about {sec * (len(n) - 1) / 60:.1f} min of training per epoch")


def run_dyhist(repo, shims, ds, seed, arm, log, ck, device, max_epochs=None):
    """main.py's loop: days in order, validation from epoch 1, best epoch by filtered validation MRR of the object direction (their
    setting), stop after 8 epochs without a new best, then test the best epoch. Exact resume."""
    import torch
    R = DyHistRun(repo, shims, ds, seed, device, arm, log); last = max_epochs or R.args.n_epochs
    st = ck.load("dyhist")
    if st is None:
        st = dict(epoch=0, pos=1, losses=[], best=-1.0, best_epoch=-1, bad=0, best_state=None, hist=[], stop=False, sec=0.0)
        log(f"    DyHist {arm} {ds} seed {seed}: fresh start")
    else:
        load_weights(R.model, st["model"]); R.opt.load_state_dict(st["opt"])
        random.setstate(st["py"]); np.random.set_state(st["np"]); torch.set_rng_state(st["torch"])
        if st["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda"])
        log(f"    DyHist {arm} {ds} seed {seed}: resumed at epoch {st['epoch']}, day {st['pos']}")

    def save():
        st.update(model=R.model.state_dict(), opt=R.opt.state_dict(), py=random.getstate(), np=np.random.get_state(),
                  torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        ck.save("dyhist", st)

    while not st["stop"] and st["epoch"] < last:
        t0 = time.time(); R.model.train()
        while st["pos"] < len(R.train):
            st["losses"].append(R.train_step(st["pos"])); st["pos"] += 1
            if ck.due("dyhist"):
                st["sec"] += time.time() - t0; t0 = time.time(); save()
        ep, rec = st["epoch"], dict(epoch=st["epoch"], loss=float(np.mean(st["losses"])))
        if not np.isfinite(rec["loss"]):
            raise RuntimeError(f"DyHist {arm}: loss {rec['loss']} at epoch {ep}")
        if ep >= 1:
            rec["valid"] = R.evaluate("valid")[0]; v = rec["valid"]["object_mrr"]
            if v < st["best"]:
                st["bad"] += 1; st["stop"] = st["bad"] >= R.args.early_stop_patience
            else:
                st.update(bad=0, best=v, best_epoch=ep, best_state={a: b.detach().cpu().clone() for a, b in R.model.state_dict().items()})
        rec["min"] = (st["sec"] + time.time() - t0) / 60; st["hist"].append(rec)
        log(f"    DyHist {arm} {ds} epoch {ep}: loss {rec['loss']:.4f}, valid MRR "
            + (f"{100 * rec['valid']['half_mrr']:.2f} (object {100 * rec['valid']['object_mrr']:.2f})" if "valid" in rec else "not run (their rule)")
            + f", best object {100 * max(st['best'], 0):.2f} at epoch {st['best_epoch']}, measured {rec['min']:.1f} min")
        st.update(epoch=ep + 1, pos=1, losses=[], sec=0.0); save()
    if st["best_state"] is None:
        raise RuntimeError("DyHist: no validated epoch")
    load_weights(R.model, st["best_state"]); te, dump = R.evaluate("test")
    log(f"    DyHist {arm} {ds} seed {seed}: test MRR {100 * te['half_mrr']:.2f} both directions, {100 * te['object_mrr']:.2f} object only (ties half)")
    return dict(arm=arm, dataset=ds, seed=seed, best_epoch=st["best_epoch"], valid=st["best"], epochs=st["epoch"], history=st["hist"], test=te), {"test": dump}
