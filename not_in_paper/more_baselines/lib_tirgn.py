
# ------------------------------------------------------------------------------------------------- TiRGN as a cell
# Runs the official TiRGN code (IJCAI 2022, github.com/Liyyy2122/TiRGN, pinned commit) with the command its README
# gives for each dataset. What is the authors' code, unchanged: the model (src/rrgcn.py, decoder.py, model.py), the
# R-GCN layers and graph builder (rgcn/), their argument parser and defaults (read from their main.py), the loss
# (model.get_loss), the scores (model.predict) and their ranking (utils.get_total_rank). What this runner adds:
# (1) plain-PyTorch stand-ins for the few DGL calls (the same stand-in that matched native DGL 2.1.0 to 1e-5 on FreqDiff);
# (2) the two per-time history inputs that their get_history.py writes as one .npz file per time step, computed in memory
#     with the same content (a 0/1 matrix of every (s, r, o) / (s, o, r) seen at an earlier time); identical by
#     construction and checked against their script's logic in preflight;
# (3) main.py's training loop written out as a function with exact resume (model, Adam, every random state, epoch
#     order and position inside the epoch) and every finished epoch's validation in the result;
# (4) a second ranking of the same scores with ties counted half (our rule for every method), and a dump of the
#     100 best-scored entities of every test question from the selected checkpoint.
# main.py has no seed; the runner seeds python, numpy and torch. Model selection is theirs: the epoch with the best
# RAW validation MRR (ties go to the later epoch), evaluated every epoch from epoch 1 (main.py skips epoch 0).
import os, sys, re, time, json, pickle, random, shutil, subprocess, argparse, types
import numpy as np

TIRGN_URL = "https://github.com/Liyyy2122/TiRGN.git"
TIRGN_COMMIT = "4b74c98b24b200a138e22b7e69f948f0f8d0232a"
# our dataset name -> TiRGN folder. Our ICEWS14 is the RE-GCN split that TiRGN ships as ICEWS14s (byte-identical);
# TiRGN's own "ICEWS14" folder is a different split that the other papers in our tables do not use.
TIRGN_FOLDER = {"ICEWS14": "ICEWS14s", "ICEWS18": "ICEWS18", "ICEWS05-15": "ICEWS05-15", "GDELT": "GDELT",
                "YAGO": "YAGO", "WIKI": "WIKI"}
_COMMON = ("--history-rate 0.3 --dilate-len 1 --lr 0.001 --evaluate-every 1 --n-hidden 200 --self-loop "
           "--decoder timeconvtranse --encoder convgcn --layer-norm --weight 0.5 --entity-prediction "
           "--relation-prediction --discount 1 --task-weight 0.7 --save checkpoint")
# the README's command per dataset (ICEWS14 line used for ICEWS14s); --gpu is set by the runner
TIRGN_README = {
    "ICEWS14": "--train-history-len 9 --test-history-len 9 --n-layers 2 --add-static-graph --angle 14",
    "ICEWS18": "--train-history-len 10 --test-history-len 10 --n-layers 2 --add-static-graph --angle 10",
    "ICEWS05-15": "--train-history-len 15 --test-history-len 15 --n-layers 2 --add-static-graph --angle 10",
    "WIKI": "--train-history-len 2 --test-history-len 2 --n-layers 2 --angle 10",
    "YAGO": "--train-history-len 1 --test-history-len 1 --n-layers 1 --angle 10",
    "GDELT": "--train-history-len 7 --test-history-len 7 --n-layers 2 --angle 10",
}
# TiRGN paper values as listed in the FreqDiff/NADEx comparison tables (time-aware filtered MRR x100)
TIRGN_PAPER = {"ICEWS14": 44.0, "ICEWS18": 33.7, "ICEWS05-15": 50.0, "GDELT": 21.7}
TIRGN_SHIMS_EXTRA = {
    "dgl/data/__init__.py": "",
    "dgl/data/utils.py": ("# TiRGN's knowledge_graph.py imports these DGL download helpers for RDF datasets it never loads here.\n"
                          "# _get_dgl_url only builds a URL string at import time.\n"
                          "def _get_dgl_url(path):\n    return 'https://data.dgl.ai/' + path\n\n\n"
                          "def _missing(*a, **k):\n    raise RuntimeError('DGL download helpers are not available (not needed for TKG data)')\n\n\n"
                          "download = extract_archive = get_download_dir = _missing\n"),
    "rdflib/__init__.py": "# TiRGN's knowledge_graph.py imports rdflib only for RDF entity-classification datasets (not used).\n",
}


def fetch_tirgn(root, log):
    repo = os.path.join(root, "TiRGN")
    ok = os.path.exists(os.path.join(repo, "src", "main.py")) and all(
        os.path.exists(os.path.join(repo, "data", f, "train.txt")) for f in TIRGN_FOLDER.values())
    if not ok:
        shutil.rmtree(repo, ignore_errors=True)
        tmp = repo + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", TIRGN_URL, tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "-q", TIRGN_COMMIT], check=True)
        os.replace(tmp, repo)
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head and head != TIRGN_COMMIT:
        raise RuntimeError(f"TiRGN checkout is at {head}, expected {TIRGN_COMMIT}")
    log(f"TiRGN code at {repo} (commit {TIRGN_COMMIT[:10]})")
    return repo


def write_tirgn_shims(root, base_shims):
    d = os.path.join(root, "shims_tirgn")
    for rel, src in list(base_shims.items()) + list(TIRGN_SHIMS_EXTRA.items()):
        p = os.path.join(d, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(src)
    return d


def tirgn_args(repo, ds, gpu, n_epochs=None):
    """Their argparse parser (copied at run time from their main.py, so every default is theirs) applied to the
    README command for `ds`."""
    src = open(os.path.join(repo, "src", "main.py")).read()
    i = src.index("    parser = argparse.ArgumentParser(description='TIRGN')")
    j = src.index("    args = parser.parse_args()")
    body = "\n".join(l[4:] for l in src[i:j].splitlines())
    ns = {"argparse": argparse}
    exec(compile(body, "tirgn_main_parser", "exec"), ns)
    argv = ["-d", TIRGN_FOLDER[ds], "--gpu", str(gpu)] + _COMMON.split() + TIRGN_README[ds].split()
    if n_epochs is not None:
        argv += ["--n-epochs", str(n_epochs)]
    return ns["parser"].parse_args(argv), argv


class HistoryVocab:
    """In-memory equivalent of TiRGN's get_history.py. For a time t, their tail_history_t.npz holds a 1 at
    (s * 2R + r, o) for every (s, r, o) (inverse facts included) that occurs in train/valid/test at a time < t, and
    rel_history_t.npz a 1 at (s * E + o, r). Here each unique (s, r, o) keeps its first time; a row of the matrix
    at time t is the set of entries whose first time is < t. Same 0/1 values, no files."""

    def __init__(self, quads, num_e, num_r):
        inv = quads[:, [2, 1, 0, 3]].copy()
        inv[:, 1] += num_r
        A = np.vstack([quads[:, :4], inv]).astype(np.int64)
        self.E, self.R2 = int(num_e), 2 * int(num_r)
        key = (A[:, 0] * self.R2 + A[:, 1]) * self.E + A[:, 2]
        o = np.lexsort((A[:, 3], key))
        k = key[o]
        first = np.r_[True, k[1:] != k[:-1]]
        U = A[o][first]
        tk = U[:, 0] * self.R2 + U[:, 1]
        o1 = np.lexsort((U[:, 3], tk))
        self.tk, self.tt, self.to = tk[o1], U[o1, 3], U[o1, 2]
        rk = U[:, 0] * self.E + U[:, 2]
        o2 = np.lexsort((U[:, 3], rk))
        self.rk, self.rt, self.rr = rk[o2], U[o2, 3], U[o2, 1]

    @staticmethod
    def _rows(keys, K, T, V, t, width):
        lo = np.searchsorted(K, keys, "left")
        hi = np.searchsorted(K, keys, "right")
        ri, ci = [], []
        for i in range(len(keys)):
            if hi[i] > lo[i]:
                n = np.searchsorted(T[lo[i]:hi[i]], t, "left")
                if n:
                    ri.append(np.full(n, i, np.int64)); ci.append(V[lo[i]:lo[i] + n])
        out = np.zeros((len(keys), width), np.float32)
        if ri:
            out[np.concatenate(ri), np.concatenate(ci)] = 1.0
        return out

    def tail(self, s, r, t):
        return self._rows(s * self.R2 + r, self.tk, self.tt, self.to, t, self.E)

    def rel(self, s, o, t):
        return self._rows(s * self.E + o, self.rk, self.rt, self.rr, t, self.R2)


def _reference_history(quads, num_e, num_r, tim):
    """Their get_history.py for one time step, line for line (used only in preflight to check HistoryVocab)."""
    import scipy.sparse as sp
    import torch
    train_new_data = np.array([[q[0], q[1], q[2], q[3]] for q in quads if q[3] < tim])
    R2 = num_r * 2
    if len(train_new_data):
        train_new_data = torch.from_numpy(train_new_data)
        inverse_train_data = train_new_data[:, [2, 1, 0, 3]]
        inverse_train_data[:, 1] = inverse_train_data[:, 1] + num_r
        train_new_data = torch.cat([train_new_data, inverse_train_data])
        train_new_data = torch.unique(train_new_data[:, :3], sorted=False, dim=0).numpy()
        row = train_new_data[:, 0] * R2 + train_new_data[:, 1]
        tail_seq = sp.csr_matrix((np.ones(len(row)), (row, train_new_data[:, 2])), shape=(num_e * R2, num_e))
        rel_row = train_new_data[:, 0] * num_e + train_new_data[:, 2]
        rel_seq = sp.csr_matrix((np.ones(len(rel_row)), (rel_row, train_new_data[:, 1])), shape=(num_e * num_e, R2))
    else:
        tail_seq = sp.csr_matrix(([], ([], [])), shape=(num_e * R2, num_e))
        rel_seq = sp.csr_matrix(([], ([], [])), shape=(num_e * num_e, R2))
    return tail_seq, rel_seq


class TiRGNRun:
    """One dataset: loads their data and model exactly as main.py does."""

    def __init__(self, repo, shims, ds, seed, device, log, n_epochs=None):
        import torch
        self.repo, self.ds, self.seed, self.log = repo, ds, seed, log
        for p in (shims, repo):
            if p not in sys.path:
                sys.path.insert(0, p)
        self.cwd = os.getcwd()
        os.chdir(os.path.join(repo, "src"))
        try:
            from rgcn import utils
            from rgcn.knowledge_graph import _read_triplets_as_list
            from src.rrgcn import RecurrentRGCN
        finally:
            os.chdir(self.cwd)
        self.utils, self.RecurrentRGCN = utils, RecurrentRGCN
        self.use_cuda = device == "cuda"
        self.args, self.argv = tirgn_args(repo, ds, 0 if self.use_cuda else -1, n_epochs)
        a = self.args
        if not self.use_cuda:   # CPU test runs only: their code moves tensors with .to(gpu), so -1 must become "cpu"
            a.gpu = "cpu"
        os.chdir(os.path.join(repo, "src"))
        try:
            data = utils.load_data(a.dataset)
            self.train_list, self.train_times = utils.split_by_time(data.train)
            self.valid_list, self.valid_times = utils.split_by_time(data.valid)
            self.test_list, self.test_times = utils.split_by_time(data.test)
            self.num_nodes, self.num_rels = data.num_nodes, data.num_rels
            if a.dataset == "ICEWS14s":
                num_times = len(self.train_list) + len(self.valid_list) + len(self.test_list) + 1
            else:
                num_times = len(self.train_list) + len(self.valid_list) + len(self.test_list)
            time_interval = self.train_times[1] - self.train_times[0]
            self.ans_test = utils.load_all_answers_for_time_filter(data.test, self.num_rels, self.num_nodes, False)
            self.ans_r_test = utils.load_all_answers_for_time_filter(data.test, self.num_rels, self.num_nodes, True)
            self.ans_valid = utils.load_all_answers_for_time_filter(data.valid, self.num_rels, self.num_nodes, False)
            self.ans_r_valid = utils.load_all_answers_for_time_filter(data.valid, self.num_rels, self.num_nodes, True)
            self.quads = np.vstack([data.train, data.valid, data.test])[:, :4].astype(np.int64)
            # seeds (main.py sets none); set before the model is built so the initial weights are reproducible
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if self.use_cuda:
                torch.cuda.manual_seed_all(seed)
            if a.add_static_graph:
                st = np.array(_read_triplets_as_list("../data/" + a.dataset + "/e-w-graph.txt", {}, {}, load_time=False))
                num_static_rels = len(np.unique(st[:, 1]))
                num_words = len(np.unique(st[:, 2]))
                st[:, 2] = st[:, 2] + self.num_nodes
                static_node_id = torch.from_numpy(np.arange(num_words + data.num_nodes)).view(-1, 1).long()
                if self.use_cuda:
                    static_node_id = static_node_id.cuda(a.gpu)
            else:
                num_static_rels, num_words, st, static_node_id = 0, 0, [], None
            self.model = RecurrentRGCN(a.decoder, a.encoder, self.num_nodes, self.num_rels, num_static_rels, num_words,
                                       num_times, time_interval, a.n_hidden, a.opn, a.history_rate,
                                       sequence_len=a.train_history_len, num_bases=a.n_bases, num_basis=a.n_basis,
                                       num_hidden_layers=a.n_layers, dropout=a.dropout, self_loop=a.self_loop,
                                       skip_connect=a.skip_connect, layer_norm=a.layer_norm, input_dropout=a.input_dropout,
                                       hidden_dropout=a.hidden_dropout, feat_dropout=a.feat_dropout,
                                       aggregation=a.aggregation, weight=a.weight, discount=a.discount, angle=a.angle,
                                       use_static=a.add_static_graph, entity_prediction=a.entity_prediction,
                                       relation_prediction=a.relation_prediction, use_cuda=self.use_cuda, gpu=a.gpu,
                                       analysis=a.run_analysis)
            if self.use_cuda:
                torch.cuda.set_device(a.gpu)
                self.model.cuda()
            self.static_graph = (utils.build_sub_graph(len(static_node_id), num_static_rels, st, self.use_cuda, a.gpu)
                                 if a.add_static_graph else None)
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=a.lr, weight_decay=1e-5)
        finally:
            os.chdir(self.cwd)
        self.hv = HistoryVocab(self.quads, self.num_nodes, self.num_rels)
        self.dev = torch.device(f"cuda:{a.gpu}" if self.use_cuda else "cpu")

    # -- the two history inputs for a batch of facts (inverse facts appended, as in main.py)
    def _history(self, snap_t, t):
        import torch
        h = snap_t
        inv = h[:, [2, 1, 0, 3]].copy()
        inv[:, 1] = inv[:, 1] + self.num_rels
        h = np.concatenate([h, inv])
        tail = torch.from_numpy(self.hv.tail(h[:, 0], h[:, 1], t))
        rel = torch.from_numpy(self.hv.rel(h[:, 0], h[:, 2], t))
        if self.use_cuda:
            tail, rel = tail.cuda(), rel.cuda()
        return tail, rel

    def train_step(self, k):
        """main.py's inner loop body for training snapshot index k."""
        import torch
        a, u = self.args, self.utils
        output = self.train_list[k:k + 1]
        input_list = self.train_list[0:k] if k - a.train_history_len < 0 else self.train_list[k - a.train_history_len:k]
        history_glist = [u.build_sub_graph(self.num_nodes, self.num_rels, snap, self.use_cuda, a.gpu) for snap in input_list]
        output = [torch.from_numpy(_).long().cuda() for _ in output] if self.use_cuda else [torch.from_numpy(_).long() for _ in output]
        tail, rel = self._history(self.train_list[k][:, :4].astype(np.int64), self.train_times[k])
        loss_e, loss_r, loss_static = self.model.get_loss(history_glist, output[0], self.static_graph, tail, rel, self.use_cuda)
        loss = a.task_weight * loss_e + (1 - a.task_weight) * loss_r + loss_static
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), a.grad_norm)
        self.optimizer.step()
        self.optimizer.zero_grad()
        return loss.item(), loss_e.item(), loss_r.item(), loss_static.item()

    def evaluate(self, history_list, eval_list, eval_times, all_ans_list, dump_k=0):
        """main.py's test() with ground-truth history (mode 'train' semantics: the model in memory). Returns their raw
        and filtered entity MRR (their ranking: torch.sort order), our ties-half filtered ranks, and optionally the
        top-k dump."""
        import torch
        a, u = self.args, self.utils
        self.model.eval()
        input_list = [snap for snap in history_list[-a.test_history_len:]]
        raw_r, filt_r, half_r, dump = [], [], [], dict(query=[], top_idx=[], top_score=[])
        with torch.no_grad():
            for ti, snap in enumerate(eval_list):
                history_glist = [u.build_sub_graph(self.num_nodes, self.num_rels, g, self.use_cuda, a.gpu) for g in input_list]
                tti = torch.LongTensor(snap).to(self.dev)
                tail, rel = self._history(snap[:, :4].astype(np.int64), eval_times[ti])
                test_triples, final_score, _ = self.model.predict(history_glist, self.num_rels, self.static_graph, tti,
                                                                  tail, rel, self.use_cuda)
                # ours, on a copy (their get_total_rank overwrites the score of filtered answers in place)
                sc = final_score.float().clone()
                tt = test_triples.cpu().numpy()
                tgt = torch.as_tensor(tt[:, 2], device=sc.device)
                true_sc = sc.gather(1, tgt.view(-1, 1)).squeeze(1)
                rows, cols = [], []
                ans = all_ans_list[ti]
                for j, (h, r, t_, _) in enumerate(tt):
                    for x in ans[int(h)][int(r)]:
                        if x != t_:
                            rows.append(j); cols.append(x)
                if rows:
                    sc[torch.as_tensor(rows, device=sc.device), torch.as_tensor(cols, device=sc.device)] = -float("inf")
                gt = (sc > true_sc.view(-1, 1)).sum(1).double()
                eq = (sc == true_sc.view(-1, 1)).sum(1).double() - 1.0
                half_r.append((1.0 + gt + 0.5 * eq).cpu().numpy())
                if dump_k:
                    v, ix = torch.topk(final_score.float(), dump_k, dim=1)
                    dump["query"].append(np.c_[tt[:, :3], np.full(len(tt), eval_times[ti])])
                    dump["top_idx"].append(ix.cpu().numpy().astype(np.int32)); dump["top_score"].append(v.cpu().numpy())
                _, _, rk_raw, rk_filt = u.get_total_rank(test_triples, final_score, all_ans_list[ti], eval_bz=1000, rel_predict=0)
                raw_r.append(rk_raw.cpu().numpy()); filt_r.append(rk_filt.cpu().numpy())
                input_list.pop(0)
                input_list.append(snap)
        raw_r, filt_r, half_r = np.concatenate(raw_r), np.concatenate(filt_r), np.concatenate(half_r)
        out = dict(raw_mrr=float(np.mean(1.0 / raw_r)), filt_mrr=float(np.mean(1.0 / filt_r)),
                   half_mrr=float(np.mean(1.0 / half_r)), half_h1=float(np.mean(half_r <= 1)), half_h3=float(np.mean(half_r <= 3)),
                   half_h10=float(np.mean(half_r <= 10)), filt_h1=float(np.mean(filt_r <= 1)), filt_h3=float(np.mean(filt_r <= 3)),
                   filt_h10=float(np.mean(filt_r <= 10)), tied_share=float(np.mean(half_r != np.floor(half_r))), n=int(len(half_r)))
        if dump_k:
            dump = {k: np.concatenate(v) for k, v in dump.items()}
            dump.update(rank_ties_half=half_r, rank_authors=filt_r)
        return out, (dump if dump_k else None)


def tirgn_preflight(repo, shims, ds, log, device="cpu"):
    """Seconds, before any training: code, data, their parser, the model builds, one training step runs, and the
    in-memory history equals their get_history.py at three time steps."""
    import torch
    R = TiRGNRun(repo, shims, ds, 0, device, log, n_epochs=1)
    q = R.quads
    times = np.unique(q[:, 3])
    for t in (times[1], times[len(times) // 2], times[-1]):
        ref_tail, ref_rel = _reference_history(q, R.num_nodes, R.num_rels, t)
        snap = q[q[:, 3] == t][:50]
        inv = snap[:, [2, 1, 0, 3]].copy(); inv[:, 1] += R.num_rels
        h = np.concatenate([snap, inv])
        a = R.hv.tail(h[:, 0], h[:, 1], t)
        b = np.asarray(ref_tail[h[:, 0] * R.num_rels * 2 + h[:, 1]].todense(), np.float32)
        b[b != 0] = 1
        c = R.hv.rel(h[:, 0], h[:, 2], t)
        d = np.asarray(ref_rel[h[:, 0] * R.num_nodes + h[:, 2]].todense(), np.float32)
        d[d != 0] = 1
        if not (np.array_equal(a, b) and np.array_equal(c, d)):
            raise RuntimeError(f"TiRGN preflight {ds}: in-memory history differs from get_history.py at time {t}")
    R.model.train()
    l = R.train_step(min(5, len(R.train_list) - 1))
    if not np.isfinite(l[0]):
        raise RuntimeError(f"TiRGN preflight {ds}: first training step gave loss {l}")
    log(f"    preflight TiRGN {ds}: OK ({R.num_nodes} entities, {R.num_rels} relations, {len(R.train_list)}/"
        f"{len(R.valid_list)}/{len(R.test_list)} train/valid/test snapshots; history = get_history.py at 3 times; "
        f"one step, loss {l[0]:.3f}; argv: {' '.join(R.argv)})")
    del R
    if device == "cuda":
        torch.cuda.empty_cache()


def run_tirgn(repo, shims, ds, seed, log, ck, device, n_epochs=None, every_min=10, dump_k=100, epoch_cb=None):
    """Train with main.py's loop (n_epochs from their parser: 500 unless given), validate after every epoch >= 1,
    keep the checkpoint with the best raw validation MRR (ties -> later epoch, as main.py), then test it.
    Exact resume from `ck` (PhaseCkpt): model, Adam, python/numpy/torch/CUDA random states, epoch order, position."""
    import torch, io
    from collections import OrderedDict
    R = TiRGNRun(repo, shims, ds, seed, device, log, n_epochs=n_epochs)
    a = R.args
    name = "tirgn"
    st = ck.load(name)
    if st is None:
        st = dict(epoch=0, idx=None, pos=0, losses=[], best_mrr=0.0, best_epoch=-1, best_state=None, history=[], done=False)
        log(f"    TiRGN {ds}: fresh start, {a.n_epochs} epochs; argv {' '.join(R.argv)}")
    else:
        R.model.load_state_dict(st["model"]); R.optimizer.load_state_dict(st["opt"])
        random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        log(f"    TiRGN {ds}: resumed at epoch {st['epoch']} position {st['pos']} (best raw valid MRR {st['best_mrr']:.4f} "
            f"at epoch {st['best_epoch']})")

    def save():
        st.update(model=R.model.state_dict(), opt=R.optimizer.state_dict(), py_rng=random.getstate(),
                  np_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        ck.save(name, st)

    t0 = time.time()
    while not st["done"] and st["epoch"] < a.n_epochs:
        epoch = st["epoch"]
        if st["idx"] is None:   # start of an epoch: main.py's shuffle
            R.model.train()
            idx = [_ for _ in range(len(R.train_list))]
            random.shuffle(idx)
            st.update(idx=idx, pos=0, losses=[], t_epoch=time.time())
        R.model.train()
        idx = st["idx"]
        while st["pos"] < len(idx):
            k = idx[st["pos"]]
            if k != 0:
                st["losses"].append(R.train_step(k))
            st["pos"] += 1
            if ck.due(name):
                save()
        L = np.array(st["losses"]) if st["losses"] else np.zeros((1, 4))
        rec = dict(epoch=epoch, loss=float(L[:, 0].mean()), loss_e=float(L[:, 1].mean()), loss_r=float(L[:, 2].mean()),
                   loss_static=float(L[:, 3].mean()), train_min=(time.time() - st.get("t_epoch", time.time())) / 60)
        if epoch and epoch % a.evaluate_every == 0:
            tv = time.time()
            v, _ = R.evaluate(R.train_list, R.valid_list, R.valid_times, R.ans_valid)
            rec.update(valid=v, valid_min=(time.time() - tv) / 60)
            if not (v["raw_mrr"] < st["best_mrr"]):
                st["best_mrr"], st["best_epoch"] = v["raw_mrr"], epoch
                st["best_state"] = OrderedDict((kk, vv.detach().cpu().clone()) for kk, vv in R.model.state_dict().items())
        st["history"].append(rec)
        vt = rec.get("valid")
        log(f"    TiRGN {ds} epoch {epoch}: loss {rec['loss']:.4f}; " +
            (f"valid MRR raw {vt['raw_mrr']:.4f} / filtered {vt['filt_mrr']:.4f} / ties-half {vt['half_mrr']:.4f}; "
             if vt else "no validation (main.py skips epoch 0); ") +
            f"best raw {st['best_mrr']:.4f} at epoch {st['best_epoch']}; {rec['train_min'] + rec.get('valid_min', 0):.1f} min")
        st.update(epoch=epoch + 1, idx=None, pos=0, losses=[])
        if ck.due(name) or st["epoch"] >= a.n_epochs:   # at most one save per `every_min` (exact resume from any save)
            save()
        if epoch_cb is not None:
            epoch_cb(st)
    if st["best_state"] is None:
        raise RuntimeError(f"TiRGN {ds}: no validated epoch (n_epochs={a.n_epochs})")
    if not st["done"]:
        st["done"] = True
        save()
    R.model.load_state_dict(st["best_state"])
    te, dump = R.evaluate(R.train_list + R.valid_list, R.test_list, R.test_times, R.ans_test, dump_k=dump_k)
    summ = dict(best_epoch=int(st["best_epoch"]), best_valid_raw=float(st["best_mrr"]), test=te, epochs=len(st["history"]),
                argv=R.argv, history=st["history"], session_min=(time.time() - t0) / 60)
    log(f"    TiRGN {ds}: test MRR filtered {te['filt_mrr']:.4f} (their ranking), ties-half {te['half_mrr']:.4f}, "
        f"best epoch {st['best_epoch']}")
    return summ, dump
