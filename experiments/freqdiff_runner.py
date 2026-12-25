# ------------------------------------------------------------------------------------------------- FreqDiff as a cell
# Runs the official FreqDiff code (EMNLP 2026, MIT licence, github.com/AONE-NLP/FreqDiff) unchanged, with three
# adapters: (1) plain-PyTorch stand-ins for the DGL / torch_scatter / fitlog calls it makes, (2) its two per-time
# history inputs computed in memory with the exact semantics of the authors' preprocessing scripts (tri2seq.py and
# unseen_event.py) instead of tens of GB of files, (3) a dump of its score for the top-K candidates of every valid and
# test question from the best checkpoint, which the arbiter uses as the neural cell.
import os, sys, re, time, types, argparse, subprocess, json
import numpy as np


def _prepare_data(repo, ds, log):
    d = os.path.join(repo, "data", ds)
    if not os.path.exists(os.path.join(d, "train.txt")):
        import zipfile
        with zipfile.ZipFile(os.path.join(repo, "data", f"{ds}.zip")) as z:
            z.extractall(d)
    if not os.path.exists(os.path.join(d, "e-w-graph.txt")):   # ICEWS05-15 ships ent2word.py but not its output
        subprocess.run([sys.executable, "ent2word.py"], cwd=d, check=True, env={**os.environ, "PYTHONHASHSEED": "0"},
                       stdout=subprocess.DEVNULL)
        log(f"    built e-w-graph.txt for {ds} with the authors' ent2word.py")
    return d


class SeenSeq:
    """h_r_seen_triple_<t>: for each question row at time t, the subject's last L events (o, r, time index) before t,
    in the order tri2seq.py appends them, left-padded with -1 (returned +1, as the stored csr holds seq+1)."""

    def __init__(self, lists, history_times, num_rels, L):
        self.L, self.ht = L, list(history_times)
        self.pos = {int(t): i for i, t in enumerate(history_times)}
        self.rows = []      # per time index: the question rows (s, r, o) with inverses, in getReverseSample order
        ev = {}
        for ti, m in enumerate(lists):
            inv = m[:, [2, 1, 0]].copy(); inv[:, 1] += num_rels
            full = np.concatenate([m, inv])
            self.rows.append(full)
            for s, r, o in full:
                ev.setdefault(int(s), []).append((int(o), int(r), ti))
        self.ev = {s: np.array(v, np.int64) for s, v in ev.items()}

    def get(self, t, n_rows):
        ti = self.pos[int(t)]
        rows = self.rows[ti][:, 0]
        out = np.zeros((len(rows), self.L, 3), np.int64)
        for i, s in enumerate(rows):
            e = self.ev.get(int(s))
            if e is None:
                continue
            k = np.searchsorted(e[:, 2], ti)          # events of time index < ti
            h = e[max(0, k - self.L):k]
            if len(h):
                out[i, self.L - len(h):] = h + 1
        assert len(rows) == n_rows, (len(rows), n_rows)
        return out


class TailHist:
    """h_r_history_seq_<t>: counts of (s, r) -> o over all facts (with inverses) at times before t."""

    def __init__(self, all_facts, num_e, num_r2):
        f = np.asarray(all_facts)
        key = f[:, 0] * num_r2 + f[:, 1]
        o = np.lexsort((f[:, 3], key))
        self.key, self.t, self.obj = key[o], f[o, 3], f[o, 2]
        self.ne = num_e

    def dense(self, rows, t):
        out = np.zeros((len(rows), self.ne), np.float32)
        lo = np.searchsorted(self.key, rows, "left")
        hi = np.searchsorted(self.key, rows, "right")
        for i in range(len(rows)):
            seg_t = self.t[lo[i]:hi[i]]
            k = np.searchsorted(seg_t, t, "left")
            if k:
                np.add.at(out[i], self.obj[lo[i]:lo[i] + k], 1.0)
        return out


def run_freqdiff(repo, shims, ds, out_dir, epochs, log, extra_argv=(), topk=500, device_gpu=0):
    _prepare_data(repo, ds, log)
    src = os.path.join(repo, "src")
    for p in (shims, src):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    if not torch.cuda.is_available():   # the authors' code calls .cuda() and .to(args.gpu) unconditionally
        torch.Tensor.cuda = lambda self, *a, **k: self
        _to = torch.Tensor.to

        def _to_cpu(self, *a, **k):
            if a and isinstance(a[0], int):
                a = ("cpu",) + a[1:]
            return _to(self, *a, **k)
        torch.Tensor.to = _to_cpu
    import importlib
    M = importlib.import_module("main")
    text = open(os.path.join(src, "main.py")).read()
    ptxt = text[text.index("    parser = argparse.ArgumentParser"):text.index("    args = parser.parse_args()")]
    ns = {"argparse": argparse}
    exec("def _mk():\n" + ptxt + "    return parser\n", ns)
    args = ns["_mk"]().parse_args(["--dataset", ds, "--n_epochs", str(epochs), "--gpu", str(device_gpu), *extra_argv])

    data = M.utils_entity.load_data(ds)
    tl, vl, sl = (M.utils_entity.split_by_time(x) for x in (data.train, data.valid, data.test))
    times = np.concatenate([np.array(sorted(set(x[:, 3]))) for x in (data.train, data.valid, data.test)])
    nr = data.num_rels
    vtimes = np.array(sorted(set(data.valid[:, 3])))
    seen = SeenSeq(tl + vl + sl, times, nr, args.his_max_len)
    allf = np.concatenate([data.train, data.valid, data.test])[:, :4]
    inv = allf[:, [2, 1, 0, 3]].copy(); inv[:, 1] += nr
    tail = TailHist(np.concatenate([allf, inv]), data.num_nodes, 2 * nr)

    class _NP(types.ModuleType):
        def __getattr__(self, k):
            return getattr(np, k)

        def load(self, path, *a, **k):
            m = re.search(r"h_r_seen_triple_(-?\d+)", str(path))
            if not m:
                return np.load(path, *a, **k)
            t = int(m.group(1))

            class _A:
                def tolist(s2):
                    return s2

                def toarray(s2):
                    arr = seen.get(t, len(seen.rows[seen.pos[t]]))
                    return arr.reshape(arr.shape[0], -1)
            return _A()

    class _SP(types.ModuleType):
        def __getattr__(self, k):
            import scipy.sparse as sp
            return getattr(sp, k)

        def load_npz(self, path):
            m = re.search(r"h_r_history_seq_(-?\d+)", str(path))
            t = int(m.group(1))

            class _B:
                def __getitem__(s2, rows):
                    rows = np.asarray(rows).astype(np.int64)

                    class _C:
                        def todense(s3):
                            return tail.dense(rows, t)
                    return _C()
            return _B()

    M.np, M.sp = _NP("np"), _SP("sp")
    state = dict(dump=None, valid_kwargs=None)
    dumps = {}
    orig_test = M.test

    def _write(pred, ground, test_snap, ts_, d, epoch):
        if state["dump"] is None:
            return
        p = pred.float()
        k = min(topk, p.shape[1])
        sc, ix = torch.topk(p, k, dim=1)
        g = ground.long()
        true = p.gather(1, g[:, 2:3])
        # time-aware filtered rank: other true objects of the same (s, r) at this time step are removed
        key = g[:, 0] * (2 * nr) + g[:, 1]
        _, inv = torch.unique(key, return_inverse=True)
        Mk = torch.zeros(int(inv.max()) + 1, p.shape[1], dtype=torch.bool, device=p.device)
        Mk[inv, g[:, 2]] = True
        Fm = Mk[inv]
        Fm[torch.arange(len(g), device=p.device), g[:, 2]] = False
        frank = 1 + (p.masked_fill(Fm, float("-inf")) > true).sum(1)
        rank = 1 + (p > true).sum(1)
        dumps.setdefault(state["dump"], []).append(dict(
            t=int(state["cur_time"]), spo=g.cpu().numpy().astype(np.int32),
            ix=ix.cpu().numpy().astype(np.int32), sc=sc.cpu().numpy().astype(np.float32),
            true_sc=true.squeeze(1).cpu().numpy().astype(np.float32),
            frank=frank.cpu().numpy().astype(np.int32), rank=rank.cpu().numpy().astype(np.int32)))

    def _test(*a, **kw):
        if kw.get("mode") == "eval" and state["valid_kwargs"] is None and kw.get("query_times") is not None \
                and np.array_equal(np.asarray(kw["query_times"]), vtimes):
            state["valid_kwargs"] = dict(kw)
        if kw.get("mode") != "test":
            return orig_test(*a, **kw)
        res = {}
        for name, kk in (("valid", dict(state["valid_kwargs"], mode="test")), ("test", kw)):
            state["dump"] = name
            q = list(kk["query_times"])
            it = iter(q)

            def _tw(pred, ground, test_snap, ts_, d, epoch, _it=it):
                state["cur_time"] = next(_it)
                _write(pred, ground, test_snap, ts_, d, epoch)
            M.write_pred_text = _tw
            res[name] = orig_test(*a, **kk)
            state["dump"] = None
        M.write_pred_text = lambda *a_, **k_: None
        return res["test"]

    M.write_pred_text = lambda *a, **k: None
    M.test = _test
    t0 = time.time()
    os.chdir(repo)
    M.run_experiment(args)
    os.makedirs(out_dir, exist_ok=True)
    for name, chunks in dumps.items():
        np.savez_compressed(os.path.join(out_dir, f"freqdiff_{ds}_{name}.npz"),
                            t=np.concatenate([np.full(len(c["spo"]), c["t"]) for c in chunks]),
                            spo=np.concatenate([c["spo"] for c in chunks]), ix=np.concatenate([c["ix"] for c in chunks]),
                            sc=np.concatenate([c["sc"] for c in chunks]), true_sc=np.concatenate([c["true_sc"] for c in chunks]),
                            frank=np.concatenate([c["frank"] for c in chunks]), rank=np.concatenate([c["rank"] for c in chunks]))
        fr = np.concatenate([c["frank"] for c in chunks])
        log(f"    FreqDiff {ds} {name}: filtered MRR {np.mean(1.0 / fr):.4f} on {len(fr)} questions (from the dump)")
    log(f"    FreqDiff {ds}: trained and dumped in {(time.time() - t0) / 60:.1f} min")
    return {k: len(np.concatenate([c["spo"] for c in v])) for k, v in dumps.items()}


if __name__ == "__main__":
    repo, shims, ds, out, ep = sys.argv[1:6]
    print(run_freqdiff(repo, shims, ds, out, int(ep), print, extra_argv=sys.argv[6:]))
