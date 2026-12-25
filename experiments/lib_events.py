# ======================================================================================================
# EVENTS: closure-cell world model for temporal knowledge graph forecasting (ICEWS, GDELT, YAGO, WIKI)
# One chronological pass per dataset. Every feature of a question (s, r, ?, t) uses only events before t.
# ======================================================================================================
import os, re, json, time, math, tarfile, shutil, pickle, hashlib
import numpy as np
from collections import defaultdict, Counter

# canonical source (GitHub archive of the standard preprocessed splits)
REGCN_TGZ = "https://github.com/Lee-zix/RE-GCN/raw/master/data-release.tar.gz"
DATASETS = {
    # name: (source, folder inside the archive, format). All six use the RE-GCN splits, the splits of the published
    # tables we compare with (DiffuTKG, NADEx, FreqDiff, TiRGN, RE-GCN). ICEWS14 is the folder RE-GCN calls ICEWS14s.
    "ICEWS14": ("regcn", "data/ICEWS14s", "ids"),
    "ICEWS18": ("regcn", "data/ICEWS18", "ids"),
    "ICEWS05-15": ("regcn", "data/ICEWS05-15", "ids"),
    "GDELT": ("regcn", "data/GDELT", "ids"),
    "YAGO": ("regcn", "data/YAGO", "ids"),
    "WIKI": ("regcn", "data/WIKI", "ids"),
}
FEATURES = ["rule1", "rep_same", "rep_any", "log_dt_same", "log_dt_any", "two_hop", "pop_rel", "pop_any",
            "name_cell_group", "name_cell_role", "same_group", "same_role", "is_self", "hist_len",
            "neural", "neural_top50", "graph", "graph_top50"]
ARMS = {  # arm -> features switched off (zeroed); every arm sees the same candidate set
    "full": [],
    "no_neural": ["neural", "neural_top50", "graph", "graph_top50"],
    "no_graph_cell": ["graph", "graph_top50"],
    "no_name_cells": ["name_cell_group", "name_cell_role", "same_group", "same_role"],
    "no_two_hop": ["two_hop"],
    "no_rule_cells": ["rule1"],
    "no_popularity": ["pop_rel", "pop_any"],
    "cells_only_recurrency": ["rule1", "two_hop", "pop_rel", "pop_any", "name_cell_group", "name_cell_role",
                              "same_group", "same_role", "neural", "neural_top50", "graph", "graph_top50"],
    "neural_only": [f for f in FEATURES if f not in ("neural", "neural_top50", "graph", "graph_top50")],
}


def fetch_data(root, download, log):
    """Download and unpack the RE-GCN archive once into root/raw. Returns root/raw."""
    raw = os.path.join(root, "raw")
    os.makedirs(raw, exist_ok=True)
    if not os.path.exists(os.path.join(raw, "data", "GDELT", "train.txt")):
        t = download(REGCN_TGZ, os.path.join(root, "regcn.tgz"), expect_min_bytes=10_000_000)
        with tarfile.open(t) as f:
            f.extractall(raw, [m for m in f.getmembers() if not os.path.basename(m.name).startswith("._")])
        log("  RE-GCN data unpacked")
    return raw


# ------------------------------------------------------------------------------------------------- names
def name_quotients(names, dataset):
    """Two quotients of every entity from its name: a group (country) and a role. For datasets whose names carry
    no such structure (YAGO, WIKI) every entity gets its own group and role, so the name cells are inert there."""
    grp, role = [], []
    for i, n in enumerate(names):
        if dataset.startswith("ICEWS"):
            m = re.match(r"^(.*)_\((.*)\)$", n)
            g, r = (m.group(2), m.group(1)) if m else (n, "<country-or-org>")
        elif dataset == "GDELT":   # e.g. "PRESIDENT (@GOV)", "EGYPT (EGY@ OPP REF ...)"
            m = re.match(r"^(.*?)\s*\((\w*)@\s*(.*)\)\s*$", n)
            if m:
                g = m.group(2) or "<none>"
                r = m.group(3).split()[0] if m.group(3).split() else "<none>"
                if not m.group(2):
                    g = "<none>"
            else:
                g, r = n, "<none>"
        else:
            g, r = f"<e{i}>", f"<e{i}>"
        grp.append(g)
        role.append(r)
    gm, rm = {}, {}
    return (np.array([gm.setdefault(g, len(gm)) for g in grp]), np.array([rm.setdefault(r, len(rm)) for r in role]),
            len(gm), len(rm))


# ------------------------------------------------------------------------------------------------- loading
def load_dataset(raw, name):
    src, folder, fmt = DATASETS[name]
    d = os.path.join(raw, folder)

    def rows(f):
        with open(os.path.join(d, f)) as fh:
            return [l.rstrip("\n").split("\t") for l in fh if l.strip()]

    sp = {k: rows(f"{k}.txt") for k in ("train", "valid", "test")}
    if fmt == "text":
        E, R, T = {}, {}, set()
        for k in sp:
            for s, r, o, t in sp[k]:
                E.setdefault(s, len(E)); E.setdefault(o, len(E)); R.setdefault(r, len(R)); T.add(t)
        tix = {t: i for i, t in enumerate(sorted(T))}
        names = [None] * len(E)
        for n, i in E.items():
            names[i] = n
        enc = {k: np.array([[E[s], R[r], E[o], tix[t]] for s, r, o, t in v], np.int64) for k, v in sp.items()}
    else:
        enc = {k: np.array([[int(x) for x in row[:4]] for row in v], np.int64) for k, v in sp.items()}
        names = {}
        with open(os.path.join(d, "entity2id.txt")) as fh:
            for l in fh:
                p = l.rstrip("\n").split("\t")
                if len(p) >= 2:
                    names[int(p[1])] = p[0]
        allt = np.unique(np.concatenate([v[:, 3] for v in enc.values()]))
        tix = {t: i for i, t in enumerate(allt)}
        for k in enc:
            enc[k][:, 3] = np.array([tix[t] for t in enc[k][:, 3]])
        ne = int(max(v[:, [0, 2]].max() for v in enc.values())) + 1
        names = [names.get(i, f"<e{i}>") for i in range(ne)]
    nr = int(max(v[:, 1].max() for v in enc.values())) + 1
    return dict(name=name, splits=enc, names=names, NE=len(names), NR=nr, NT=int(max(v[:, 3].max() for v in enc.values())) + 1)


def with_inverse(a, NR):
    inv = a[:, [2, 1, 0, 3]].copy()
    inv[:, 1] += NR
    return np.vstack([a, inv])


# ------------------------------------------------------------------------------------------------- the cells
class EventCells:
    def __init__(self, D, lam=0.03, window=7, hist_cap=5000, hop_k=30, n_cand=300, log=print):
        self.D, self.lam, self.W, self.cap, self.hop_k, self.ncand, self.log = D, lam, window, hist_cap, hop_k, n_cand, log
        NR = D["NR"]
        self.NE, self.NR2 = D["NE"], 2 * NR
        self.tr = with_inverse(D["splits"]["train"], NR)
        self.va = with_inverse(D["splits"]["valid"], NR)
        self.te = with_inverse(D["splits"]["test"], NR)
        self.allf = np.vstack([self.tr, self.va, self.te])
        A = self.allf[np.lexsort((self.allf[:, 3], self.allf[:, 0]))]
        self.A, self.starts = A, np.searchsorted(A[:, 0], np.arange(self.NE + 1))
        C = self.allf[np.argsort(self.allf[:, 3], kind="stable")]
        self.C, self.tst = C, np.searchsorted(C[:, 3], np.arange(D["NT"] + 1))
        self.truth = defaultdict(set)
        for s, r, o, t in self.allf:
            self.truth[(int(s), int(r), int(t))].add(int(o))
        self.grp, self.role, self.NG, self.NRo = name_quotients(D["names"], D["name"])
        self.cellG, self.cellR = defaultdict(Counter), defaultdict(Counter)
        self.emb = None

    def hist(self, s, t):
        h = self.A[self.starts[s]:self.starts[s + 1]]
        h = h[:np.searchsorted(h[:, 3], t)]
        return h[-self.cap:] if self.cap else h

    def learn_rule_confidence(self, n_queries, rng, t_max):
        """conf[rb, rh] = P(object of a past rb event of s is an answer of (s, rh, ?, t)), from training questions
        before t_max only (Laplace-style shrinkage, +5 in the denominator)."""
        q = self.tr[self.tr[:, 3] < t_max]
        q = q[rng.choice(len(q), min(n_queries, len(q)), replace=False)]
        hits = np.zeros((self.NR2, self.NR2))
        att = np.zeros((self.NR2, self.NR2))
        for s, rh, o, t in q:
            h = self.hist(s, t)
            if not len(h):
                continue
            key = np.unique(h[:, 1] * self.NE + h[:, 2])
            rb, ob = key // self.NE, key % self.NE
            np.add.at(att, (rb, rh), 1)
            good = np.isin(ob, list(self.truth[(int(s), int(rh), int(t))]))
            np.add.at(hits, (rb[good], rh), 1)
        self.conf = hits / (att + 5.0)

    def set_embedding(self, Z):
        self.emb = Z

    def features(self, s, rh, t, gvec=None):
        NE = self.NE
        h = self.hist(s, t)
        f = np.zeros((NE, len(FEATURES)), np.float32)
        if len(h):
            dt = t - h[:, 3]
            w = np.clip(self.conf[h[:, 1], rh] * np.exp(-self.lam * dt), 0, 0.999)
            f[:, 0] = 1 - np.exp(np.bincount(h[:, 2], weights=np.log1p(-w), minlength=NE))
            same = h[:, 1] == rh
            f[:, 1] = np.bincount(h[same, 2], minlength=NE)
            f[:, 2] = np.bincount(h[:, 2], minlength=NE)
            last = np.full(NE, 1e4)
            np.minimum.at(last, h[same, 2], dt[same])
            f[:, 3] = np.log1p(last)
            lasta = np.full(NE, 1e4)
            np.minimum.at(lasta, h[:, 2], dt)
            f[:, 4] = np.log1p(lasta)
            for x in np.unique(h[-self.hop_k:, 2]):
                g = self.hist(x, t)[-self.hop_k:]
                f[:, 5] += np.bincount(g[:, 2], minlength=NE)
            f[:, 13] = len(h)
        w = self.C[self.tst[max(0, t - self.W)]:self.tst[t]]
        f[:, 6] = np.bincount(w[w[:, 1] == rh][:, 2], minlength=NE)
        f[:, 7] = np.bincount(w[:, 2], minlength=NE)
        if self.emb is not None:
            Z = self.emb
            a, b, c, d = Z["Er"][s], Z["Ei"][s], Z["Rr"][rh], Z["Ri"][rh]
            e = (a * c - b * d) @ Z["Er"].T + (a * d + b * c) @ Z["Ei"].T
            f[:, 14] = e
            f[:, 15] = e >= np.partition(e, -50)[-50]
        if gvec is not None:
            f[:, 16] = gvec
            f[:, 17] = gvec >= np.partition(gvec, -50)[-50]
        gen = [0, 5, 6] + ([14] if self.emb is not None else []) + ([16] if gvec is not None else [])
        k = self.ncand // len(gen)
        parts = [np.argpartition(-f[:, j], k)[:k] for j in gen] + [np.nonzero(f[:, 2])[0]]
        cg = self.cellG.get((rh, self.grp[s]))
        if cg:
            top = [a * self.NRo + b for (a, b), _ in cg.most_common(5)]
            parts.append(np.nonzero(np.isin(self.grp * self.NRo + self.role, top))[0][:k])
        sel = np.unique(np.concatenate(parts))
        F = f[sel]
        cr = self.cellR.get((rh, self.role[s]), {})
        cg = cg or {}
        F[:, 8] = [cg.get((self.grp[e], self.role[e]), 0) for e in sel]
        F[:, 9] = [cr.get(self.role[e], 0) for e in sel]
        F[:, 10] = self.grp[sel] == self.grp[s]
        F[:, 11] = self.role[sel] == self.role[s]
        F[:, 12] = sel == s
        return sel, F

    def add_time(self, t):
        for s, r, o, _ in self.C[self.tst[t]:self.tst[t + 1]]:
            self.cellG[(r, self.grp[s])][(self.grp[o], self.role[o])] += 1
            self.cellR[(r, self.role[s])][self.role[o]] += 1

    def slice_of(self, s, rh, o, t):
        h = self.hist(s, t)
        if not len(h):
            return "no_history"
        if ((h[:, 2] == o) & (h[:, 1] == rh)).any():
            return "seen_triple"
        if (h[:, 2] == o).any():
            return "seen_pair_other_rel"
        return "unseen_pair"


def rank_of(sc, yy):
    """Rank of the true object among candidates (ties count half). 0 if it is not a candidate."""
    if not yy.any():
        return 0.0
    so = sc[yy == 1][0]
    return 1.0 / (1 + (sc > so).sum() + ((sc == so).sum() - 1) / 2)


def metrics(rr, slices=None):
    rr = np.asarray(rr, float)
    out = dict(n=int(len(rr)), MRR=float(rr.mean()), H1=float((rr >= 1).mean()), H3=float((rr >= 1 / 3.5).mean()),
               H10=float((rr >= 1 / 10.5).mean()))
    if slices is not None:
        sl = np.asarray(slices)
        out["slices"] = {k: dict(share=float((sl == k).mean()), MRR=float(rr[sl == k].mean()))
                         for k in ("seen_triple", "seen_pair_other_rel", "unseen_pair", "no_history") if (sl == k).any()}
    return out


def boot_ci(rr, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    rr = np.asarray(rr, float)
    m = [rr[rng.integers(0, len(rr), len(rr))].mean() for _ in range(n_boot)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]



# ------------------------------------------------------------------------------------------------- checkpoints
def rng_state():
    """Every random state a phase uses: numpy's global generator, torch CPU and all CUDA devices."""
    import torch
    return dict(np=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(st):
    import torch
    np.random.set_state(st["np"])
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


class PhaseCkpt:
    """Checkpoints inside one dataset, mirrored to the bucket under ckpt/<dataset>_<config hash>/<name>.pkl.
    Each save is atomic locally and uploaded at once. A rerun after any stop loads every finished phase and resumes an
    unfinished one from its last save, which is at most `every_min` minutes old. The config hash keeps checkpoints of
    other settings from being reused."""

    def __init__(self, store, dataset, cfg, every_min=10, log=print):
        h = hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:8]
        self.store, self.dir, self.every, self.log = store, f"ckpt/{dataset}_{h}", every_min * 60, log
        self.t_last = {}

    def _rel(self, name):
        return f"{self.dir}/{name}.pkl"

    def load(self, name):
        rel = self._rel(name)
        if not self.store.get(rel):
            return None
        with open(self.store._lpath(rel), "rb") as f:
            return pickle.load(f)

    def save(self, name, obj):
        rel = self._rel(name)
        p = self.store._lpath(rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(p + ".tmp", p)
        if not self.store.put(rel):
            self.log(f"  (checkpoint {rel} is saved locally but its upload failed; the next save retries)")
        self.t_last[name] = time.time()

    def due(self, name):
        return time.time() - self.t_last.setdefault(name, time.time()) > self.every


# ------------------------------------------------------------------------------------------------- neural cell
def train_complex(facts, NE, NR2, dim, epochs, device, seed, log, batch=2000, lr=0.1, reg=5e-3, ck=None, name="complex"):
    """Static ComplEx with 1-N cross-entropy (reciprocal relations already in `facts`). Returns numpy embeddings.
    With a PhaseCkpt `ck`: a finished run is loaded, an unfinished one resumes from its last epoch-end save."""
    import torch
    if ck is not None:
        done = ck.load(name + "_done")
        if done is not None:
            log(f"    ComplEx: {name} already finished, loaded from the bucket")
            return done
    torch.manual_seed(seed)
    X = torch.tensor(facts[:, :3], device=device)
    emb = [torch.nn.Embedding(n, dim).to(device) for n in (NE, NE, NR2, NR2)]
    for e in emb:
        torch.nn.init.normal_(e.weight, std=1e-3)
    Er, Ei, Rr, Ri = emb
    opt = torch.optim.Adagrad([p for e in emb for p in e.parameters()], lr=lr)
    t0 = time.time()
    ep0 = 0
    st = ck.load(name) if ck is not None else None
    if st is not None:
        for e, w in zip(emb, st["w"]):
            e.load_state_dict(w)
        opt.load_state_dict(st["opt"])
        set_rng_state(st["rng"])
        ep0 = st["epoch"]
        log(f"    ComplEx: {name} resumed after epoch {ep0}/{epochs}")
    for ep in range(ep0, epochs):
        perm = torch.randperm(len(X), device=device)
        tot = 0.0
        for i in range(0, len(X), batch):
            b = X[perm[i:i + batch]]
            a_, b_, c_, d_ = Er(b[:, 0]), Ei(b[:, 0]), Rr(b[:, 1]), Ri(b[:, 1])
            sc = (a_ * c_ - b_ * d_) @ Er.weight.T + (a_ * d_ + b_ * c_) @ Ei.weight.T
            loss = torch.nn.functional.cross_entropy(sc, b[:, 2]) + reg * (
                (a_ ** 2).sum() + (b_ ** 2).sum() + (c_ ** 2).sum() + (d_ ** 2).sum()) / len(b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"    ComplEx epoch {ep + 1}/{epochs}: loss {tot:.1f} ({time.time() - t0:.0f}s)")
        if ck is not None and ep + 1 < epochs and ck.due(name):
            ck.save(name, dict(w=[e.state_dict() for e in emb], opt=opt.state_dict(), epoch=ep + 1, rng=rng_state()))
    Z = {k: e.weight.detach().float().cpu().numpy() for k, e in zip(("Er", "Ei", "Rr", "Ri"), emb)}
    if ck is not None:
        ck.save(name + "_done", Z)
    return Z


# ------------------------------------------------------------------------------------------------- one dataset
def run_dataset(D, cfg, log, device="cpu", progress_every=50, ck=None):
    """The whole experiment for one dataset. Returns (summary dict, per-question arrays).
    With a PhaseCkpt `ck` every phase is checkpointed to the bucket: rule confidences, both neural cells (epoch-end
    saves), the arbiter's training rows, the fitted arbiters, and the scoring stream (every `ck.every` seconds, at the
    end of a time step). After any stop the rerun continues from the last save and gives the same result."""
    import lightgbm as lgb
    rng = np.random.default_rng(cfg["seed"])
    t_start = time.time()
    M = EventCells(D, lam=cfg["lam"], window=cfg["window"], hist_cap=cfg["hist_cap"], hop_k=cfg["hop_k"],
                   n_cand=cfg["n_cand"], log=log)
    tfirst = int(min(M.va[:, 3].min(), M.te[:, 3].min()))
    T0 = int(np.quantile(M.tr[:, 3], cfg["ranker_train_quantile"]))   # neural cell sees only facts before T0
    cst = ck.load("rule_conf") if ck is not None else None
    if cst is not None:
        M.conf = cst["conf"]
        rng.bit_generator.state = cst["rng"]
    else:
        M.learn_rule_confidence(cfg["conf_queries"], rng, T0)
        if ck is not None:
            ck.save("rule_conf", dict(conf=M.conf, rng=rng.bit_generator.state))
    log(f"  {D['name']}: {M.NE} entities, {M.NR2 // 2} relations, {D['NT']} time steps; "
        f"name groups {M.NG}, roles {M.NRo}; T0={T0}, first valid/test step {tfirst}")
    S = ck.load("stream") if ck is not None else None     # where the scoring stream stopped, if it did
    timing = S["timing"] if S is not None else {}
    t_begin = S["t_next"] if S is not None else 0
    if cfg["neural"] and t_begin <= tfirst:
        t0 = time.time()
        Z_stale = train_complex(M.tr[M.tr[:, 3] < T0], M.NE, M.NR2, cfg["dim"], cfg["epochs"], device, cfg["seed"], log,
                                ck=ck, name="complex_stale")
        timing.setdefault("neural_train_s", time.time() - t0)
        M.set_embedding(Z_stale)
    G = None
    if cfg.get("graph"):
        from_lib = globals().get("RecurrentGraphForecaster")
        snaps = snapshots(M.allf)
        G = from_lib(M.NE, M.NR2, dim=cfg["graph_dim"], k=cfg["graph_k"], device=device, seed=cfg["seed"])
        t1 = time.time()
        G.fit(snaps, 1, T0, cfg["graph_epochs"], log, ck=ck, name="graph_stale")
        timing.setdefault("graph_train_s", time.time() - t1)
    q = M.tr[(M.tr[:, 3] >= T0) & (M.tr[:, 3] < tfirst)]
    q = q[rng.choice(len(q), min(cfg["ranker_queries"], len(q)), replace=False)]
    byt = defaultdict(list)
    for k, Q in (("train", q), ("valid", M.va), ("test", M.te)):
        for row in Q:
            byt[int(row[3])].append((k, row))
    TX, TY, TG = [], [], []
    models, out = {}, {k: dict(rr={a: [] for a in ARMS}, slice=[], recall=[], graph_raw=[]) for k in ("valid", "test")}
    n_parts, n_saved = 0, 0
    if S is not None:
        out, n_parts = S["out"], S["n_parts"]
        if t_begin <= tfirst:
            for i in range(n_parts):
                P = ck.load(f"arbiter_rows_{i}")
                TX += P["X"]; TY += P["Y"]; TG += P["G"]
            n_saved = len(TG)
        for t in range(t_begin):             # rebuild the abstract name cells up to the stop (cheap counters)
            M.add_time(t)
        log(f"  {D['name']}: resumed the scoring stream at step {t_begin}/{D['NT']} from the bucket")
    fidx = {f: i for i, f in enumerate(FEATURES)}

    def at_tfirst():
        t0 = time.time()
        X = Y = None
        n_loaded = 0
        for arm, drop in ARMS.items():      # one arbiter per arm; each is saved as soon as it is fitted
            if not (cfg["neural"] or cfg.get("graph")) and arm == "neural_only":
                continue
            if not cfg.get("graph") and arm == "no_graph_cell":
                continue
            R = ck.load(f"arbiter_{arm}") if ck is not None else None
            if R is not None:
                models[arm] = R
                n_loaded += 1
                continue
            if X is None:
                X, Y = np.vstack(TX), np.concatenate(TY)
            Xa = X.copy()
            Xa[:, [fidx[f] for f in drop]] = 0
            nseed = cfg["ranker_seeds"] if arm in cfg["multi_seed_arms"] else 1
            models[arm] = [lgb.LGBMRanker(objective="lambdarank", n_estimators=cfg["trees"], learning_rate=0.05,
                                          num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                          colsample_bytree=0.9, random_state=cfg["seed"] + j, verbose=-1,
                                          deterministic=True, force_row_wise=True)
                           .fit(Xa, Y, group=TG) for j in range(nseed)]
            if ck is not None:
                ck.save(f"arbiter_{arm}", models[arm])
        timing.setdefault("ranker_fit_s", time.time() - t0)
        log(f"  arbiters ready at step {tfirst}: {len(models) - n_loaded} fitted on {len(TG)} questions, "
            f"{n_loaded} loaded from the bucket")
        del X, Y
        TX.clear(); TY.clear()
        if G is not None and cfg["neural_refit"]:
            t1 = time.time()
            G.fit(snaps, 1, tfirst, cfg["graph_refit_epochs"], log, ck=ck, name="graph_refit")
            timing.setdefault("graph_refit_s", time.time() - t1)
        if cfg["neural"] and cfg["neural_refit"]:
            t1 = time.time()
            M.set_embedding(train_complex(M.tr, M.NE, M.NR2, cfg["dim"], cfg["epochs"], device, cfg["seed"], log,
                                          ck=ck, name="complex_refit"))
            timing.setdefault("neural_refit_s", time.time() - t1)
        elif cfg["neural"] and t_begin > tfirst:
            M.set_embedding(train_complex(M.tr[M.tr[:, 3] < T0], M.NE, M.NR2, cfg["dim"], cfg["epochs"], device,
                                          cfg["seed"], log, ck=ck, name="complex_stale"))

    if t_begin > tfirst:
        at_tfirst()
    t0 = time.time()
    for t in range(t_begin, D["NT"]):
        if t == tfirst:
            at_tfirst()
        pend = []   # valid/test questions at this step, scored in one batch per arm (fast; avoids per-question threads)
        todo = byt.get(t, [])
        GV = None
        if G is not None and todo:
            GV = G.scores_at(snaps, t, np.array([r[1][0] for r in todo]), np.array([r[1][1] for r in todo]))
        for qi, (k, (s, rh, o, _)) in enumerate(todo):
            gv = GV[qi] if GV is not None else None
            if gv is not None and k != "train":   # the neural forecaster alone, over all entities (a baseline)
                g2 = gv.copy()
                g2[list(M.truth[(int(s), int(rh), int(t))] - {int(o)})] = -1
                out[k]["graph_raw"].append(1.0 / (1 + (g2 > g2[o]).sum()))
            sel, F = M.features(s, rh, t, gv)
            filt = M.truth[(int(s), int(rh), int(t))] - {int(o)}
            keep = np.fromiter((c not in filt for c in sel), bool, len(sel))
            F, yy = F[keep], (sel[keep] == o).astype(np.int8)
            if k == "train":
                TX.append(F); TY.append(yy); TG.append(len(yy))
                continue
            pend.append((k, F, yy, M.slice_of(s, rh, o, t)))
        if pend:
            FF = np.vstack([p[1] for p in pend])
            cuts = np.cumsum([0] + [len(p[2]) for p in pend])
            scores = {}
            for arm, ms in models.items():
                Fa = FF.copy()
                Fa[:, [fidx[f] for f in ARMS[arm]]] = 0
                scores[arm] = np.mean([m.predict(Fa) for m in ms], axis=0)
            for i, (k, F, yy, sl) in enumerate(pend):
                o_ = out[k]
                o_["slice"].append(sl)
                o_["recall"].append(bool(yy.any()))
                for arm in models:
                    o_["rr"][arm].append(rank_of(scores[arm][cuts[i]:cuts[i + 1]], yy))
        M.add_time(t)
        if progress_every and t % progress_every == 0:
            log(f"    {D['name']} step {t}/{D['NT']} ({time.time() - t0:.0f}s)")
        if ck is not None and t + 1 < D["NT"] and (ck.due("stream") or t + 1 == tfirst):
            if t < tfirst and len(TG) > n_saved:      # new arbiter rows since the last save go in their own part
                ck.save(f"arbiter_rows_{n_parts}", dict(X=TX[n_saved:], Y=TY[n_saved:], G=TG[n_saved:]))
                n_parts, n_saved = n_parts + 1, len(TG)
            ck.save("stream", dict(t_next=t + 1, out=out, n_parts=n_parts, timing=timing))
    timing["stream_s"] = timing.get("stream_s", 0.0) + time.time() - t0
    summary = dict(dataset=D["name"], cfg=cfg, timing=timing, n_entities=M.NE, n_relations=M.NR2 // 2,
                   name_groups=M.NG, name_roles=M.NRo, T0=T0, tfirst=tfirst, results={},
                   resumed_from_step=int(t_begin) if t_begin else None)
    arrays = {}
    for k in ("valid", "test"):
        summary["results"][k] = {}
        for arm, rr in out[k]["rr"].items():
            if arm not in models:
                continue
            m = metrics(rr, out[k]["slice"])
            if k == "test":
                m["MRR_CI95"] = boot_ci(rr)
            summary["results"][k][arm] = m
            arrays[f"{k}_{arm}"] = np.asarray(rr, np.float32)
        summary["results"][k]["candidate_recall"] = float(np.mean(out[k]["recall"]))
        if out[k]["graph_raw"]:
            summary["results"][k]["graph_forecaster_alone"] = metrics(out[k]["graph_raw"], out[k]["slice"])
            arrays[f"{k}_graph_raw"] = np.asarray(out[k]["graph_raw"], np.float32)
        arrays[f"{k}_slice"] = np.asarray(out[k]["slice"])
    summary["timing"]["total_s"] = time.time() - t_start
    return summary, arrays
