# ------------------------------------------------------------------------------------------------- LogCL as a cell
# Runs the official LogCL code (ICDE 2024, github.com/WeiChen3690/LogCL, pinned commit) with its README command, twice:
#   released : their code path unchanged. For each day and direction the model receives every question of that day.
#   strict   : the same weights shapes, layers, loss and schedule, but a question sees only itself:
#              (a) the entity gate (query_mask) is built from the question's own subject and relation; every candidate
#                  gets the zero gate that their code gives to an entity that is not asked about;
#              (b) the global graph holds all past facts instead of those picked by the day's questions.
# Authors' code, unchanged: model classes, layers, decoder, graph builder, ranking, argument parser. Added here: seeds,
# exact resume, a ties-counted-half ranking, a plain-PyTorch stand-in for the few DGL calls, and an in-memory version of
# get_his_subg.py (checked equal to their function in preflight).
import os, sys, time, random, shutil, subprocess, argparse
import numpy as np

LOGCL_URL = "https://github.com/WeiChen3690/LogCL.git"
LOGCL_COMMIT = "0c0f5536c98c67714c2c95fc5b2245a45968d466"
LOGCL_README = ("--train-history-len 7 --test-history-len 7 --dilate-len 1 --lr 0.001 --n-layers 2 --evaluate-every 1 "
                "--n-hidden 200 --self-loop --decoder convtranse --encoder uvrgcn --layer-norm --weight 0.5 "
                "--entity-prediction --angle 10 --discount 1 --pre-weight 0.9 --pre-type all --add-static-graph "
                "--temperature 0.03")   # README command; the README gives one command, for ICEWS14
LOGCL_PAPER = {"ICEWS14": 48.87, "ICEWS18": 35.67, "ICEWS05-15": 57.04}


LOGCL_SHIMS = {"dgl/nn/__init__.py": "", "dgl/nn/pytorch/__init__.py": "",
               "dgl/nn/pytorch/softmax.py": "def edge_softmax(*a, **k):\n    raise RuntimeError('only used by layers that the README command does not run')\n"}


def write_logcl_shims(base_dir):
    """Adds to the DGL stand-in the one extra import LogCL's layers.py makes (used only by its unused GAT layers)."""
    for rel, src in LOGCL_SHIMS.items():
        os.makedirs(os.path.dirname(os.path.join(base_dir, rel)), exist_ok=True)
        with open(os.path.join(base_dir, rel), "w") as fh:
            fh.write(src)
    return base_dir


def fetch_logcl(root, log, ds_list=("ICEWS14",)):
    """Pinned clone, their data.zip unpacked, and their ent2word.py run once with a fixed hash seed (it numbers words
    from a Python set, so without a fixed seed the numbering changes between processes)."""
    repo = os.path.join(root, "LogCL")
    if not os.path.exists(os.path.join(repo, "data", "ICEWS14", "train.txt")):
        shutil.rmtree(repo, ignore_errors=True)
        tmp = repo + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", LOGCL_URL, tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "-q", LOGCL_COMMIT], check=True)
        shutil.unpack_archive(os.path.join(tmp, "data.zip"), tmp)
        os.replace(tmp, repo)
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if head != LOGCL_COMMIT:
        raise RuntimeError(f"LogCL checkout is at {head}, expected {LOGCL_COMMIT}")
    for ds in ds_list:
        d = os.path.join(repo, "data", ds)
        if not os.path.exists(os.path.join(d, "e-w-graph.txt")):
            subprocess.run([sys.executable, "ent2word.py"], cwd=d, check=True, stdout=subprocess.DEVNULL,
                           env=dict(os.environ, PYTHONHASHSEED="0"))
    log(f"LogCL code at {repo} (commit {LOGCL_COMMIT[:10]})")
    return repo


ONE_COPY = "SMALL"   # a folder name their loader accepts and their release does not ship


def make_one_copy(repo, log):
    """ICEWS14 with one row per event, in data/SMALL. The CAMEO codebook has 8 event types coded as two rows with the
    actors reversed. One of the two rows is kept, chosen at random with a fixed seed; Host a visit becomes Make a visit
    and Receive peacekeepers becomes Provide, with the actors swapped. Entities, relations and static graph unchanged.
    valid_filter.txt and test_filter.txt hold every true fact of the day, including the dropped copies, so that a true
    partner is never ranked as a wrong answer."""
    src, dst = (os.path.join(repo, "data", x) for x in ("ICEWS14", ONE_COPY))
    names = [l.rstrip("\n").split("\t")[0].replace(" ", "_") for l in open(os.path.join(src, "relation2id.txt"), encoding="utf-8")]
    sym = [names.index(n) for n in ("Consult", "Engage_in_negotiation", "Sign_formal_agreement", "Discuss_by_telephone", "Meet_at_a_'third'_location")]
    swap = {names.index("Host_a_visit"): names.index("Make_a_visit"),
            names.index("Receive_deployment_of_peacekeepers"): names.index("Provide_military_protection_or_peacekeeping")}
    os.makedirs(dst, exist_ok=True); rng = np.random.default_rng(163); sizes = {}
    for f in ("stat.txt", "entity2id.txt", "relation2id.txt", "e-w-graph.txt"):
        shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
    for n in ("train", "valid", "test"):
        b = np.unique(np.loadtxt(os.path.join(src, n + ".txt"), dtype=np.int64)[:, :4], axis=0); k = len(b); every = [b.copy()]
        for h, m in swap.items():
            x = b[:, 1] == h; b[x] = np.c_[b[x, 2], np.full(x.sum(), m), b[x, 0], b[x, 3]]
        b = np.unique(b, axis=0); y = np.isin(b[:, 1], sym); c = b[y]; every += [b, c[:, [2, 1, 0, 3]]]
        c = np.unique(np.c_[np.minimum(c[:, 0], c[:, 2]), c[:, 1], np.maximum(c[:, 0], c[:, 2]), c[:, 3]], axis=0)
        f = rng.random(len(c)) < .5; c[f] = c[f][:, [2, 1, 0, 3]]; b = np.concatenate([b[~y], c])
        np.savetxt(os.path.join(dst, n + ".txt"), b[np.lexsort((b[:, 2], b[:, 1], b[:, 0], b[:, 3]))], fmt="%d", delimiter="\t"); sizes[n] = (k, len(b))
        if n != "train":
            every = np.unique(np.concatenate(every), axis=0)
            if not {tuple(x) for x in b.tolist()} <= {tuple(x) for x in every.tolist()}:
                raise RuntimeError(f"one-copy ICEWS14: the {n} filter misses a kept row")
            np.savetxt(os.path.join(dst, n + "_filter.txt"), every[np.argsort(every[:, 3], kind="stable")], fmt="%d", delimiter="\t")
    if sizes != {"train": (74845, 65221), "valid": (8514, 7323), "test": (7371, 6462)}:
        raise RuntimeError(f"one-copy ICEWS14 has unexpected sizes {sizes}")
    log(f"    one-copy ICEWS14 written: rows before and after {sizes}")


def logcl_args(repo, ds, use_cl=False):
    """Their argparse parser, copied at run time from their main.py, applied to the README command."""
    src = open(os.path.join(repo, "src", "main.py"), encoding="utf-8").read()
    i = src.index("    parser = argparse.ArgumentParser(description='LogCL')")
    j = src.index("    args = parser.parse_args()")
    ns = {"argparse": argparse}
    exec(compile("\n".join(l[4:] for l in src[i:j].splitlines()), "logcl_main_parser", "exec"), ns)
    return ns["parser"].parse_args(["-d", ds] + LOGCL_README.split() + (["--use-cl"] if use_cl else []))


class PastFacts:
    """All facts (both directions) before a snapshot index, unique with frequency, sorted by (s, r, o)."""

    def __init__(self, snaps, num_e, num_r):
        self.E, self.R2, self.snaps, self.num_r = num_e, 2 * num_r, snaps, num_r
        self.codes = []
        for x in snaps:
            x = x[:, :3].astype(np.int64)
            inv = np.stack([x[:, 2], x[:, 1] + num_r, x[:, 0]], 1)
            a = np.concatenate([x, inv])
            self.codes.append((a[:, 0] * self.R2 + a[:, 1]) * self.E + a[:, 2])
        self.last = (None, None)

    def before(self, k):
        if self.last[0] != k:
            c, f = np.unique(np.concatenate(self.codes[:k]), return_counts=True)
            self.last = (k, np.stack([c // self.E // self.R2, c // self.E % self.R2, c % self.E, f], 1))
        return self.last[1]

    def released(self, k, questions, subjects):
        """Their get_sample_from_history_graph for one direction: edges whose source is in `subjects` or is a past
        answer to any (s, r) of `questions`. For the inverse direction they pass the FORWARD subjects (dst_set in
        their code), which are that day's answers; kept as released."""
        a = self.before(k)
        sr = np.unique(questions[:, 0].astype(np.int64) * self.R2 + questions[:, 1])
        two = a[np.isin(a[:, 0] * self.R2 + a[:, 1], sr), 2]
        return a[np.isin(a[:, 0], np.union1d(two, subjects))]


class LogCLRun:
    def __init__(self, repo, shims, ds, seed, device, arm, log, use_cl=False):
        import torch
        assert arm in ("released", "strict"), arm
        self.arm, self.ds, self.log, self.repo = arm, ds, log, repo
        for p in (shims, repo):
            if p not in sys.path:
                sys.path.insert(0, p)
        cwd = os.getcwd()
        os.chdir(repo)
        try:
            from rgcn import utils
            from rgcn.knowledge_graph import _read_triplets_as_list
            from src.rrgcn import RecurrentRGCN
            a = self.args = logcl_args(repo, ds, use_cl)
            a.gpu = 0 if device == "cuda" else "cpu"
            self.u, self.dev = utils, torch.device("cuda:0" if device == "cuda" else "cpu")
            data = utils.load_data(a.dataset)
            self.train, self.valid, self.test = (utils.split_by_time(x) for x in (data.train, data.valid, data.test))
            self.NE, self.NR = data.num_nodes, data.num_rels
            days = int(os.environ.get("LCL_TEST_DAYS", "0"))   # offline test hook only: first days of each split
            if days:
                self.train, self.valid, self.test = self.train[:days], self.valid[:2], self.test[:2]
            ff = {k: os.path.join("data", ds, k + "_filter.txt") for k in ("valid", "test")}   # one-copy data only
            self.ans = {k: utils.load_all_answers_for_time_filter(np.loadtxt(ff[k], dtype=np.int64) if os.path.exists(ff[k]) else x,
                                                                  self.NR, self.NE, False)
                        for k, x in (("valid", data.valid), ("test", data.test))}
            if [len(self.ans[k]) for k in ("valid", "test")] != [len(utils.split_by_time(x)) for x in (data.valid, data.test)]:
                raise RuntimeError("LogCL: the filter and the questions have different days")
            st = np.array(_read_triplets_as_list(f"./data/{ds}/e-w-graph.txt", {}, {}, load_time=False))
            nsr, nw = len(np.unique(st[:, 1])), len(np.unique(st[:, 2]))
            st[:, 2] += self.NE
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if device == "cuda":
                torch.cuda.manual_seed_all(seed); torch.cuda.set_device(0)
            self.model = RecurrentRGCN(
                a.decoder, a.encoder, self.NE, self.NR, nsr, nw, a.n_hidden, a.opn, sequence_len=a.train_history_len,
                num_bases=a.n_bases, num_basis=a.n_basis, num_hidden_layers=a.n_layers, dropout=a.dropout,
                self_loop=a.self_loop, skip_connect=a.skip_connect, layer_norm=a.layer_norm,
                input_dropout=a.input_dropout, hidden_dropout=a.hidden_dropout, feat_dropout=a.feat_dropout,
                aggregation=a.aggregation, weight=a.weight, pre_weight=a.pre_weight, discount=a.discount, angle=a.angle,
                use_static=a.add_static_graph, pre_type=a.pre_type, use_cl=a.use_cl, temperature=a.temperature,
                entity_prediction=a.entity_prediction, relation_prediction=a.relation_prediction, use_cuda=True,
                gpu=a.gpu, analysis=a.run_analysis).to(self.dev)
            self.static = utils.build_sub_graph(nw + self.NE, nsr, st, True, a.gpu)
            self.opt = torch.optim.Adam(self.model.parameters(), lr=a.lr, weight_decay=1e-5)
        finally:
            os.chdir(cwd)
        self.past = PastFacts(self.train, self.NE, self.NR)

    # -- inputs ------------------------------------------------------------------------------------------------------
    def directions(self, snap):
        inv = snap[:, [2, 1, 0]].copy()
        inv[:, 1] += self.NR
        return snap[:, :3], inv

    def glist(self, snaps):
        return [self.u.build_sub_graph(self.NE, self.NR, g, True, self.args.gpu) for g in snaps]

    def pairs(self, trip):
        """Their e2r: distinct subjects of the day's questions, and the distinct relations asked about each."""
        import torch
        d = {}
        for s, r in trip[:, :2].tolist():
            d.setdefault(s, set()).add(r)
        ent = sorted(d)
        idx, span, n = [], [], 0
        for e in ent:
            span.append((n, n + len(d[e]))); idx.extend(d[e]); n += len(d[e])
        return [torch.as_tensor(x, device=self.dev).long() for x in (np.array(ent), np.array(span), np.array(idx))]

    def graph(self, k, trip, fwd_subjects, arm):
        rows = self.past.before(k) if arm == "strict" else self.past.released(k, trip, fwd_subjects)
        return self.u.build_graph(self.NE, self.NR, rows, True, self.args.gpu)

    # -- strict scoring: the question's own gate only -----------------------------------------------------------------
    def strict_scores(self, trip, graph, k, glist, train):
        import torch
        import torch.nn.functional as F
        m, R2 = self.model, 2 * self.NR
        uq, back = torch.unique(trip[:, 0] * R2 + trip[:, 1], return_inverse=True)
        us, ur = torch.div(uq, R2, rounding_mode="floor"), uq % R2
        base = m.dynamic_emb                                                  # as their predict()
        if train:                                                             # as their get_loss()
            base = m.w4(torch.cat([m.dynamic_emb, torch.cos(m.weight_t2 * 0 + m.bias_t2).repeat(self.NE, 1)], 1))
        own = m.w1(torch.cat([base[us], m.emb_rel[ur]], 1))
        seen = []
        hook = m.w2.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0]))
        try:
            cand, _, r_emb, _, his_r, steps, rels = m.forward(graph, k, torch.zeros(self.NE, m.h_dim, device=self.dev), glist,
                                                       self.static, True)
        finally:
            hook.remove()
        assert len(seen) == len(steps) == len(glist)
        if train and m.use_cl:                                                # as their get_loss(); none of it reads the list
            s, r = trip[:, 0], trip[:, 1]
            one = m.w_cl(torch.cat([m.his_ent[s], his_r[r]], 1))
            self.cl = sum(m.get_loss_conv(one, m.w_cl(torch.cat([h[s], q[r]], 1))) for h, q in zip(steps, rels))
        att = torch.stack([F.softmax(m.w2(own + c[us]), 1) * h[us] for c, h in zip(seen, steps)]).mean(0)
        subj = F.normalize(att) + steps[-1][us]
        subj = F.normalize(subj) if m.layer_norm else subj
        his = F.normalize(F.softmax(m.w5(own + m.his_ent[us]), 1) * m.his_ent[us])
        t2 = torch.stack([back, trip[:, 1], trip[:, 2]], 1)
        sc, _ = m.decoder_ob.forward(subj, r_emb, t2, his, m.pre_weight, m.pre_type, partial_embeding=torch.tanh(cand))
        return torch.log(F.softmax(sc, 1))

    # -- training and evaluation ----------------------------------------------------------------------------------------
    def train_step(self, k):
        import torch
        import torch.nn.functional as F
        a = self.args
        hist = self.glist(self.train[max(0, k - a.train_history_len):k])
        fwd, inv = self.directions(self.train[k])
        out = []
        for trip in (fwd, inv):                                               # main.py: one update per direction
            g, t = self.graph(k, trip, fwd[:, 0], self.arm), torch.from_numpy(trip).long().to(self.dev)
            if self.arm == "released":
                le, _, ls, lc = self.model.get_loss(self.pairs(trip), g, k, hist, t, self.static, True)
                loss = le + ls + lc
            else:
                loss = F.nll_loss(self.strict_scores(t, g, k, hist, True), t[:, 2]) + (self.cl if a.use_cl else 0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), a.grad_norm)
            self.opt.step(); self.opt.zero_grad()
            out.append(loss.item())
        return float(np.mean(out))

    def evaluate(self, split, arm=None, limit=None):
        """main.py's test(): true history step by step, global graph from training facts only. Returns their filtered
        MRR, ours with ties counted half, and per-question ranks."""
        import torch
        arm, a = arm or self.arm, self.args
        ev, before = (self.valid, self.train) if split == "valid" else (self.test, self.train + self.valid)
        hist = list(before[-a.test_history_len:])
        self.model.eval()
        ra, rh, qs, K = [], [], [], len(self.train)
        with torch.no_grad():
            for ti, snap in enumerate(ev[:limit]):
                gl = self.glist(hist)
                fwd, inv = self.directions(snap)
                for trip in (fwd, inv):
                    g, t = self.graph(K, trip, fwd[:, 0], arm), torch.from_numpy(trip).long().to(self.dev)
                    if arm == "released":
                        _, sc = self.model.predict(self.pairs(trip), g, ti, gl, self.NR, self.static, t, True)
                    else:
                        sc = self.strict_scores(t, g, ti, gl, False)
                    s2 = sc.double().clone()
                    true = s2.gather(1, t[:, 2:3])
                    ij = [(j, x) for j, (h, r, o) in enumerate(trip.tolist()) for x in self.ans[split][ti][h][r] if x != o]
                    if ij:
                        ij = torch.as_tensor(ij, device=self.dev)
                        s2[ij[:, 0], ij[:, 1]] = -float("inf")
                    rh.append((1 + (s2 > true).sum(1) + ((s2 == true).sum(1) - 1) / 2).cpu().numpy())
                    ra.append(self.u.get_total_rank(t, sc, self.ans[split][ti], eval_bz=1000, rel_predict=0)[3].cpu().numpy())
                    qs.append(np.c_[trip, np.full(len(trip), ti)])
                hist = hist[1:] + [snap]
        ra, rh = np.concatenate(ra), np.concatenate(rh)
        return dict(filt_mrr=float((1 / ra).mean()), half_mrr=float((1 / rh).mean()), h1=float((rh <= 1).mean()),
                    h3=float((rh <= 3).mean()), h10=float((rh <= 10).mean()), n=len(rh)), dict(rank=rh, question=np.concatenate(qs))


def logcl_preflight(repo, shims, ds, log, device, use_cl=False):
    """Before training: (1) the in-memory global graph equals their function's; (2) for a day with a single question,
    strict scoring equals the released predict() for every candidate except the subject itself (whose gate the released
    code sets and strict leaves at zero); (3) with a whole day, strict scores do not change when the other questions
    are removed, and the released ones do; (4) one training step per arm is finite."""
    import torch
    R = LogCLRun(repo, shims, ds, 0, device, "released", log, use_cl)
    # their function, taken from main.py by text: main.py itself cannot be imported, because it imports
    # src/hyperparameter_range.py, which is not in the released repository
    src = open(os.path.join(repo, "src", "main.py"), encoding="utf-8").read()
    import pandas as pd
    cap = []
    G = dict(np=np, pd=pd, build_graph=lambda n, r, t, c, g: cap.append(np.asarray(t)))
    exec(compile(src[src.index("def get_sample_from_history_graph3("):src.index("def test(model")], "logcl_main_graph", "exec"), G)
    k, sr = min(40, len(R.train) - 1), {}   # any day with 7 days of history
    for x in R.train[:k]:
        for s, r, o in x[:, :3].tolist():
            sr.setdefault((s, r), set()).add(o); sr.setdefault((o, r + R.NR), set()).add(s)
    G["get_sample_from_history_graph3"](np.concatenate([x[:, :3] for x in R.train[:k]]), sr, R.train[k][:, :3], R.NE, R.NR, True, R.args.gpu)
    fwd, inv = R.directions(R.train[k])
    for trip, ref in zip((fwd, inv), cap):
        if not np.array_equal(R.past.released(k, trip, fwd[:, 0]), ref):
            raise RuntimeError("LogCL preflight: the in-memory global graph differs from their function")
    R.model.eval()
    gl, t = R.glist(R.train[k - 7:k]), torch.from_numpy(fwd).long().to(R.dev)
    g = R.graph(k, fwd, fwd[:, 0], "strict")
    with torch.no_grad():
        full_s = R.strict_scores(t, g, 0, gl, False).exp()
        full_r = R.model.predict(R.pairs(fwd), g, 0, gl, R.NR, R.static, t, True)[1].exp()
        d_one = d_inv = d_rel = 0.0
        for j in range(min(5, len(fwd))):
            one = R.model.predict(R.pairs(fwd[j:j + 1]), g, 0, gl, R.NR, R.static, t[j:j + 1], True)[1][0]
            st1 = R.strict_scores(t[j:j + 1], g, 0, gl, False)[0]
            m = torch.arange(R.NE, device=R.dev) != t[j, 0]
            z = lambda x: x[m] - x[m].mean()                                 # softmax constant depends on the subject entry
            d_one = max(d_one, (z(one) - z(st1)).abs().max().item())
            d_inv = max(d_inv, (full_s[j] - st1.exp()).abs().max().item())
            d_rel = max(d_rel, (full_r[j] - one.exp()).abs().max().item())
    if d_one > 2e-3 or d_inv > 1e-4 or not d_rel > 10 * max(d_inv, 1e-7):
        raise RuntimeError(f"LogCL preflight: strict/one-question {d_one:.2e}, strict invariance {d_inv:.2e}, released change {d_rel:.2e}")
    d_cl = 0.0
    if use_cl:                                                               # same graph: the two contrastive losses agree
        with torch.no_grad():
            ref = R.model.get_loss(R.pairs(fwd), g, k, gl, t, R.static, True)[3].item()
            R.strict_scores(t, g, k, gl, True); d_cl = abs(R.cl.item() - ref) / abs(ref)
        if not d_cl < 1e-3:
            raise RuntimeError(f"LogCL preflight: contrastive loss differs from theirs by {d_cl:.2e} (relative)")
    losses = {}
    for arm in ("released", "strict"):
        R.arm = arm; R.model.train(); losses[arm] = R.train_step(5)
        if not np.isfinite(losses[arm]):
            raise RuntimeError(f"LogCL preflight: {arm} loss {losses[arm]}")
    log(f"    preflight LogCL {ds}{' with --use-cl' if use_cl else ''}: OK. Global graph equals theirs; strict = released with one question (max diff {d_one:.1e}); "
        f"strict unchanged by other questions ({d_inv:.1e}); released changes by {d_rel:.1e}; contrastive loss off by {d_cl:.1e}; first losses {losses}")


def load_weights(model, state):
    """LogCL's layers store the relation embedding they are given as an attribute at the first forward pass, so a saved
    state holds extra '...rel_emb' keys that a fresh model does not have. They are rewritten at every forward pass."""
    have = set(model.state_dict())
    extra = [k for k in state if k not in have]
    if any(not k.endswith(".rel_emb") for k in extra):
        raise RuntimeError(f"LogCL checkpoint has unexpected keys {extra}")
    model.load_state_dict({k: v for k, v in state.items() if k in have})   # strict: anything missing raises


def run_logcl(repo, shims, ds, seed, arm, log, ck, device, max_epochs=None, patience=5, cb=None, use_cl=False):
    """main.py's loop: days in order, validation from epoch 1, best filtered validation MRR, stop after 5 epochs
    without a new best (their rule), then test the best epoch. Exact resume."""
    import torch
    R = LogCLRun(repo, shims, ds, seed, device, arm, log, use_cl)
    last = max_epochs or R.args.n_epochs
    st = ck.load("logcl")
    if st is None:
        st = dict(epoch=0, pos=1, losses=[], best=-1.0, best_epoch=-1, bad=0, best_state=None, hist=[], stop=False, sec=0.0)
        log(f"    LogCL {arm} {ds} seed {seed}: fresh start")
    else:
        load_weights(R.model, st["model"]); R.opt.load_state_dict(st["opt"])
        random.setstate(st["py"]); np.random.set_state(st["np"]); torch.set_rng_state(st["torch"])
        if st["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda"])
        log(f"    LogCL {arm} {ds} seed {seed}: resumed at epoch {st['epoch']}, day {st['pos']}")

    def save():
        st.update(model=R.model.state_dict(), opt=R.opt.state_dict(), py=random.getstate(), np=np.random.get_state(),
                  torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        ck.save("logcl", st)

    while not st["stop"] and st["epoch"] < last:
        t0 = time.time()
        R.model.train()
        while st["pos"] < len(R.train):
            st["losses"].append(R.train_step(st["pos"]))
            st["pos"] += 1
            if ck.due("logcl"):
                st["sec"] += time.time() - t0; t0 = time.time()
                save()
        ep, rec = st["epoch"], dict(epoch=st["epoch"], loss=float(np.mean(st["losses"])))
        if ep >= 1:
            rec["valid"] = R.evaluate("valid")[0]
            v = rec["valid"]["filt_mrr"]
            if v < st["best"]:
                st["bad"] += 1
                st["stop"] = st["bad"] >= patience
            else:
                st.update(bad=0, best=v, best_epoch=ep, best_state={a: b.detach().cpu().clone() for a, b in R.model.state_dict().items()})
        rec["min"] = (st["sec"] + time.time() - t0) / 60
        st["hist"].append(rec)
        log(f"    LogCL {arm} {ds} epoch {ep}: loss {rec['loss']:.4f}, valid MRR "
            + (f"{100 * rec['valid']['filt_mrr']:.2f}" if "valid" in rec else "not run (their rule)")
            + f", best {100 * max(st['best'], 0):.2f} at epoch {st['best_epoch']}, measured {rec['min']:.1f} min")
        st.update(epoch=ep + 1, pos=1, losses=[], sec=0.0)
        save()
        if cb:
            cb(st)
    if st["best_state"] is None:
        raise RuntimeError("LogCL: no validated epoch")
    load_weights(R.model, st["best_state"])
    te, dump = R.evaluate("test")
    out = dict(arm=arm, use_cl=use_cl, dataset=ds, seed=seed, best_epoch=st["best_epoch"], valid=st["best"], epochs=st["epoch"], history=st["hist"], test=te)
    dumps = {"test": dump}
    if arm == "released":                                                    # same weights, list taken away at test time
        out["test_strict_scoring"], dumps["test_strict_scoring"] = R.evaluate("test", arm="strict")
    log(f"    LogCL {arm} {ds} seed {seed}: test MRR {100 * te['filt_mrr']:.2f} (theirs), {100 * te['half_mrr']:.2f} (ties half)")
    return out, dumps
