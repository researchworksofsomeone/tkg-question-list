# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "lightgbm>=4.0",
#     "huggingface_hub>=1.5",
# ]
# ///
# Witness transfer (CPU): single-source and leave-one-graph-out rankers, per-graph channel weights, capacity test.
# Seed 1 replicate. No buttons, no time limit, no retries. Every result goes to the Hugging Face bucket.

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Witness transfer: does one witness-coordinate ranker work on every graph? (CPU, 6 datasets)

    **Idea.** If the witness cells are the right coordinates for forecasting, the ranking rule written in them should
    barely depend on which world produced the events. Time steps are 15 minutes on GDELT, days on ICEWS and years on
    YAGO/WIKI, so the ranker reads unit-free coordinates: ages as ratios to the subject's latest event, counts as
    shares, popularity over event-count windows (bit-identical under any change of time unit; tested exactly).

    **What runs.**
    - Phase A, per dataset: rule confidences from training questions before the 75% train quantile; 20,000 later
      training questions give the rows; in-domain rankers per variant (uf_names, uf_nonames, uf_norule, raw_names,
      raw_nonames) plus a tiny one (100 trees x 4 leaves) for the capacity test.
    - Phase C, per target: (1) a leave-one-graph-out (LOGO) ranker trained on every other graph (ICEWS14 and
      ICEWS05-15 never serve each other); (2) about 20 channel weights per base ranker (own, LOGO, GDELT), fitted on
      the target's TRAINING rows only, never on valid or test.
    - Phase B, per dataset: one chronological pass; every test question is scored by every ranker on the same
      candidates. Also the query-set audit (Proposition 3) and a certificate that questions scored alone get exactly
      the batch scores.

    **Tests.** Pre-registered in run log #132: KT1 to KT5 (single-source zero-shot transfer from GDELT, POSTRA,
    the Theorem-2 gap predictor, unit invariance, failure sites). Added in run log #137, before any test run:
    - KT1c: LOGO plus channel weights within 1.0 MRR of in-domain on at least 3 of 5 targets;
    - KCAP: the tiny ranker within 0.5 of the 400 x 63 ranker on at least 4 of 6 datasets.

    **Seed 1.** Identical to the seed-0 run except the random seed (question sampling, rule-confidence sample, LightGBM seeds) and its own bucket folder `witness_transfer_seed1/`, so it can run at the same time as the other seeds on another machine. Seed 0 measured on a 4-core Kaggle CPU: about 4-5 h in total (phase A 22 min, phase B 2.3 h of which GDELT 1.7 h).

    **Compute.** CPU only. Expected time about 6-8 h in total on a molab CPU machine. Measured on Dec 15 by running this exact notebook on real GDELT, ICEWS14 and YAGO on a slower 4-core test machine that was also running other jobs: phase A took 31-53 min per dataset there (6 rankers each), phase C 8-35 min per target, phase B 5.6 min for ICEWS14 test (14,742 questions) and 7.3 min for YAGO (40,052). The molab ranker fits run about 4x faster than that machine (measured on the same LightGBM fits), so on molab: phase A about 1-1.5 h for all six datasets, phase C about 1-1.5 h (each LOGO ranker trains on four or five other graphs), phase B about 3-5 h, of which GDELT (610,482 test questions) is 2-4 h. Peak RAM was 9 GB with three graphs loaded; expect about 12-16 GB with all six. The log prints progress every 50 time steps.

    No buttons, no time limit, no retries. Phase A and C results and each phase-B checkpoint (every 10 minutes) go to
    the bucket at once; a restart reads finished work back and resumes the running dataset.

    **Results.** `hf://buckets/<bucket>/witness_transfer_seed1/`: `results/`, `reports/REPORT.md`,
    `exports/witness_transfer_results.zip`.
    """)
    return


@app.cell
def _():
    # ---- SETUP -----------------------------------------------------------------------------------------------
    import os, sys, subprocess, importlib, gc, json, time, zipfile, resource
    try:
        import huggingface_hub as _hh
        if tuple(int(x) for x in _hh.__version__.split(".")[:2]) < (1, 5):
            raise ImportError(_hh.__version__)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=1.5"], check=True)
    try:
        import lightgbm
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm>=4.0"], check=True)
        import lightgbm
    import scipy, numpy as np
    import marimo as mo
    WORK = os.path.abspath(os.environ.get("WT_WORK", "wt_work"))
    os.makedirs(WORK, exist_ok=True)
    N_JOBS = int(os.environ.get("WT_JOBS", os.cpu_count() or 1))
    print(f"work folder {WORK}; numpy {np.__version__}, scipy {scipy.__version__}, lightgbm {lightgbm.__version__}; "
          f"{N_JOBS} CPU threads", flush=True)
    return N_JOBS, WORK, gc, importlib, json, mo, np, os, resource, sys, time, zipfile


@app.cell
def _(WORK, importlib, os, sys):
    # ---- LIBRARY (the same file as not_in_paper/transfer/wt_lib.py) ----------------------------------------
    WT_SRC = r'''"""Witness transfer (WT): one ranker over entity-agnostic witness cells, trained on a SOURCE graph and applied unchanged
to every other graph. Nothing is fitted on a target: the target is only read (its history up to time t, and rule
confidences counted on its own training facts, exactly as the in-domain ranker reads them).

Two feature sets over the SAME candidates:
  RAW  - the closure learner's witness cells without neural cells (counts, log1p ages in the dataset's own time unit,
         exp(-0.03 dt) decay, a 7-step popularity window). Units differ by dataset: 15 min (GDELT), day (ICEWS),
         year (YAGO, WIKI).
  UF   - unit-free coordinates of the same evidence: shares instead of counts, ages relative to the subject's most
         recent event (log a - log a_min, so a change of time unit cancels exactly), power-law decay (a_min / a)^0.5,
         recency rank, event-count popularity windows. Theorem 1: a per-question shift leaves a ranking unchanged.
Variants: {raw, uf} x {names, nonames}; "nonames" zeroes the four name-cell columns in training and scoring.

Phase A (per dataset): rule confidences from training questions before T0 (75% train quantile); 20,000 training
questions in [T0, first valid/test step) give the rows; one LambdaRank model per variant. These are the in-domain
rankers, and those of GDELT, ICEWS18 and YAGO are also the SOURCE rankers.
Phase B (per dataset as target): one chronological pass; every TEST question is scored by the target's own rankers and
by every source's rankers. A random 3,000-question subsample of valid (score vectors of the own rankers) calibrates
each ranker's softmax temperature on its home data; a random 2,000-question subsample of test keeps all score vectors
for the Theorem-2 gap predictor. Query-set audit (Proposition 3) and a batch-independence certificate run on test.
Every history statistic of a question at time t uses only events with time < t. No retries anywhere.
"""
import os, re, io, json, time, tarfile, shutil, pickle, hashlib, math
import numpy as np
from collections import defaultdict, Counter

REGCN_TGZ = "https://github.com/Lee-zix/RE-GCN/raw/master/data-release.tar.gz"
DATASETS = {"ICEWS14": "data/ICEWS14s", "ICEWS18": "data/ICEWS18", "ICEWS05-15": "data/ICEWS05-15",
            "GDELT": "data/GDELT", "YAGO": "data/YAGO", "WIKI": "data/WIKI"}
SOURCES = ["GDELT", "ICEWS18", "YAGO"]
MAIN_SOURCE, MAIN_VARIANT = "GDELT", "uf_names"           # pre-registered (run log #132)
TARGETS5 = ["ICEWS14", "ICEWS18", "ICEWS05-15", "YAGO", "WIKI"]
FEAT_RAW = ["rule1", "rep_same", "rep_any", "log_dt_same", "log_dt_any", "two_hop", "pop_rel", "pop_any",
            "name_cell_group", "name_cell_role", "same_group", "same_role", "is_self", "hist_len"]
FEAT_UF = ["rule_nodecay", "rule_pow", "share_same", "share_any", "rel_age_same", "rel_age_any", "recency_rank",
           "share_two_hop", "share_pop_rel", "share_pop_any", "share_cell_group", "share_cell_role", "same_group",
           "same_role", "is_self", "log_hist_len",
           # witness likelihood-ratio coordinates (family "lr"): the world's own evidence weights, counted from history
           "llr_level", "hit_W3", "hit_W2", "hit_W1", "hit_pop"]
N_UF = 16                  # the "uf" family uses the first 16 columns; "lr" uses all
LR_ALPHA = 20.0            # shrinkage of a relation's level rates towards the dataset's rates
NAME_COLS = {"raw": [8, 9, 10, 11], "uf": [10, 11, 12, 13]}
RULE_COLS = {"raw": [0], "uf": [0, 1]}
# uf_norule: no rule confidence (the only cell whose table is counted from the dataset's own past answers)
VARIANTS = ["uf_names", "uf_nonames", "uf_norule", "raw_names", "raw_nonames"]
MISSING_LOGAGE = 50.0      # larger than any log age ratio (log 1e6 = 13.8)
POW = 0.5                  # power-law decay exponent of rule_pow, fixed a priori (not tuned on any data)
NW_REL, NW_ANY = 1000, 5000   # event-count popularity windows of the UF set
TINY = (100, 4, 0.1)       # (trees, leaves, learning rate) of the tiny in-domain ranker (capacity test), fixed a priori
LOGO_EXCLUDE = {"ICEWS14": {"ICEWS05-15"}, "ICEWS05-15": {"ICEWS14"}}   # same world and years: not a different graph
CH_L2 = 1e-3               # channel weights: L2 = CH_L2 x (training questions with an answer), fixed a priori
CFG = dict(seed=0, lam=0.03, window=7, hist_cap=5000, hop_k=30, n_cand=300, ranker_train_quantile=0.75,
           conf_queries=60000, ranker_queries=20000, lr_queries=20000, trees=400, valid_sub=3000, test_sub=2000, cert_n=200,
           ckpt_every_min=10)
# zero-shot numbers of POSTRA (arXiv 2506.06367, Table 1), source GDELT, test MRR x100
POSTRA_FROM_GDELT = {"ICEWS14": 43.7, "ICEWS18": 27.2, "ICEWS05-15": 45.5, "YAGO": 63.3}
# our earlier in-domain closure_events run (seed 0; candidates also from the neural generators), test MRR x100
CLOSURE_EVENTS = {"full": {"ICEWS14": 47.08, "ICEWS18": 35.17, "ICEWS05-15": 52.93, "GDELT": 25.84, "YAGO": 91.91, "WIKI": 83.13},
                  "no_neural": {"ICEWS14": 46.51, "ICEWS18": 34.14, "ICEWS05-15": 52.71, "GDELT": 25.60, "YAGO": 91.82, "WIKI": 82.99}}

_LOGF = None


def set_logfile(p):
    global _LOGF
    _LOGF = p
    os.makedirs(os.path.dirname(p), exist_ok=True)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOGF:
        with open(_LOGF, "a") as f:
            f.write(line + "\n")


# ------------------------------------------------------------------------------------------------- data
def download(url, dst, expect_min_bytes):
    """One plain download. Any failure raises with the URL and the error (no retries)."""
    if os.path.exists(dst) and os.path.getsize(dst) >= expect_min_bytes:
        return dst
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    local = os.environ.get("WT_LOCAL_TGZ")          # offline test hook only
    if local:
        shutil.copyfile(local, dst)
        return dst
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "tkg-research/1.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(dst + ".part", "wb") as f:
        shutil.copyfileobj(r, f, 8 << 20)
    n = os.path.getsize(dst + ".part")
    if n < expect_min_bytes:
        raise RuntimeError(f"download of {url} gave {n} bytes, expected at least {expect_min_bytes}")
    os.replace(dst + ".part", dst)
    return dst


def fetch_data(root):
    raw = os.path.join(root, "raw")
    if not os.path.exists(os.path.join(raw, "data", "GDELT", "train.txt")):
        t = download(REGCN_TGZ, os.path.join(root, "regcn.tgz"), 1 if os.environ.get("WT_LOCAL_TGZ") else 10_000_000)
        os.makedirs(raw, exist_ok=True)
        with tarfile.open(t) as f:
            f.extractall(raw, [m for m in f.getmembers() if not os.path.basename(m.name).startswith("._")])
        log("RE-GCN data unpacked")
    for n, d in DATASETS.items():
        for sp in ("train", "valid", "test", "entity2id"):
            p = os.path.join(raw, d, f"{sp}.txt")
            if not os.path.exists(p):
                raise FileNotFoundError(f"{n}: {p} is missing after unpacking the RE-GCN archive")
    return raw


def name_quotients(names, dataset):
    """Group and role of every entity from its name (same as the closure learner). YAGO/WIKI: inert (own group/role)."""
    grp, role = [], []
    for i, n in enumerate(names):
        if dataset.startswith("ICEWS"):
            m = re.match(r"^(.*)_\((.*)\)$", n)
            g, r = (m.group(2), m.group(1)) if m else (n, "<country-or-org>")
        elif dataset == "GDELT":
            m = re.match(r"^(.*?)\s*\((\w*)@\s*(.*)\)\s*$", n)
            if m:
                g = m.group(2) or "<none>"
                r = m.group(3).split()[0] if m.group(3).split() else "<none>"
            else:
                g, r = n, "<none>"
        else:
            g, r = f"<e{i}>", f"<e{i}>"
        grp.append(g)
        role.append(r)
    gm, rm = {}, {}
    return (np.array([gm.setdefault(g, len(gm)) for g in grp]), np.array([rm.setdefault(r, len(rm)) for r in role]),
            len(gm), len(rm))


def load_dataset(raw, name):
    """Integer ids, time stamps remapped to consecutive indices over all splits (as the closure learner)."""
    d = os.path.join(raw, DATASETS[name])
    enc = {}
    for k in ("train", "valid", "test"):
        with open(os.path.join(d, f"{k}.txt")) as fh:
            enc[k] = np.array([[int(x) for x in l.rstrip("\n").split("\t")[:4]] for l in fh if l.strip()], np.int64)
    allt = np.unique(np.concatenate([v[:, 3] for v in enc.values()]))
    for k in enc:
        enc[k][:, 3] = np.searchsorted(allt, enc[k][:, 3])
    names = {}
    with open(os.path.join(d, "entity2id.txt")) as fh:
        for l in fh:
            p = l.rstrip("\n").split("\t")
            if len(p) >= 2:
                names[int(p[1])] = p[0]
    ne = int(max(v[:, [0, 2]].max() for v in enc.values())) + 1
    ne = max(ne, max(names) + 1 if names else 0)
    nr = int(max(v[:, 1].max() for v in enc.values())) + 1
    return dict(name=name, splits=enc, names=[names.get(i, f"<e{i}>") for i in range(ne)], NE=ne, NR=nr, NT=len(allt))


def with_inverse(a, NR):
    inv = a[:, [2, 1, 0, 3]].copy()
    inv[:, 1] += NR
    return np.vstack([a, inv])


# ------------------------------------------------------------------------------------------------- the bucket
class Store:
    """Local mirror WORK/<prefix>/... uploaded to hf://buckets/<bucket>/<prefix>/... (local_dir = offline test hook)."""

    def __init__(self, work, bucket, token, prefix, local_dir=None):
        self.work, self.bucket, self.token, self.prefix, self.local_dir = work, bucket, token, prefix, local_dir
        self.api = None
        if not local_dir:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
            if not hasattr(api, "batch_bucket_files"):
                raise ImportError("huggingface_hub >= 1.5 is needed for Storage Buckets (pip install -U huggingface_hub)")
            self.api = api

    def lpath(self, rel):
        return os.path.join(self.work, self.prefix, *rel.split("/"))

    def put(self, rel):
        src = self.lpath(rel)
        if self.local_dir:
            dst = os.path.join(self.local_dir, self.prefix, *rel.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst + ".tmp"); os.replace(dst + ".tmp", dst)
        else:
            self.api.batch_bucket_files(self.bucket, add=[(src, f"{self.prefix}/{rel}")], token=self.token)

    def listing(self, prefix_full):
        if self.local_dir:
            base = os.path.join(self.local_dir, *prefix_full.split("/"))
            out = {}
            for dp, _, fs in os.walk(base):
                for f in fs:
                    p = os.path.join(dp, f)
                    out[os.path.relpath(p, self.local_dir).replace(os.sep, "/")] = os.path.getsize(p)
            return out
        out = {}
        for it in self.api.list_bucket_tree(self.bucket, prefix=prefix_full, recursive=True, token=self.token):
            if getattr(it, "size", None) is not None:
                out[it.path] = it.size
        return out

    def get_full(self, full, dst):
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        if self.local_dir:
            shutil.copyfile(os.path.join(self.local_dir, *full.split("/")), dst)
            return dst
        from huggingface_hub import download_bucket_files
        download_bucket_files(self.bucket, [(full, dst + ".part")], token=self.token)
        os.replace(dst + ".part", dst)
        return dst

    def exists(self, rel):
        return f"{self.prefix}/{rel}" in self.listing(f"{self.prefix}/{rel.rsplit('/', 1)[0]}")

    def pull(self, rel):
        return self.get_full(f"{self.prefix}/{rel}", self.lpath(rel))

    def save_json(self, rel, obj):
        p = self.lpath(rel); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w") as f:
            json.dump(obj, f, indent=1, default=_jsonable)
        os.replace(p + ".tmp", p); self.put(rel)

    def save_pickle(self, rel, obj):
        p = self.lpath(rel); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(p + ".tmp", p); self.put(rel)

    def load_pickle(self, rel):
        """The bucket copy if it exists (pulled), else None."""
        if not self.exists(rel):
            return None
        self.pull(rel)
        with open(self.lpath(rel), "rb") as f:
            return pickle.load(f)

    def save_npz(self, rel, **arrs):
        p = self.lpath(rel); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "wb") as f:
            np.savez_compressed(f, **arrs)
        os.replace(p + ".tmp", p); self.put(rel)

    def probe(self):
        rel = f"probe/{int(time.time())}.txt"
        p = self.lpath(rel); os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write("probe")
        self.put(rel)
        if f"{self.prefix}/{rel}" not in self.listing(f"{self.prefix}/probe"):
            raise RuntimeError("the probe file was uploaded but is not listed in the bucket")
        if self.local_dir:
            os.remove(os.path.join(self.local_dir, self.prefix, *rel.split("/")))
        else:
            self.api.batch_bucket_files(self.bucket, delete=[f"{self.prefix}/{rel}"], token=self.token)
        return True


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


# ------------------------------------------------------------------------------------------------- witness cells
class WitnessCells:
    """The closure learner's cells without neural cells, computed in two coordinate systems over one candidate set."""

    def __init__(self, D, cfg):
        self.D = D
        self.lam, self.W, self.cap, self.hop_k, self.ncand = cfg["lam"], cfg["window"], cfg["hist_cap"], cfg["hop_k"], cfg["n_cand"]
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
        order = np.argsort(C[:, 1], kind="stable")          # per relation: positions in C, in time order
        self.rel_pos = order
        self.rel_start = np.searchsorted(C[order, 1], np.arange(self.NR2 + 1))
        self.truth = defaultdict(set)
        for s, r, o, t in self.allf.tolist():
            self.truth[(s, r, t)].add(o)
        self.grp, self.role, self.NG, self.NRo = name_quotients(D["names"], D["name"])
        self.cellG, self.cellR = defaultdict(Counter), defaultdict(Counter)
        self.conf = None
        self.lr = self.hr = None
        self.t_added = 0

    def hist(self, s, t):
        h = self.A[self.starts[s]:self.starts[s + 1]]
        h = h[:np.searchsorted(h[:, 3], t)]
        return h[-self.cap:] if self.cap else h

    def learn_rule_confidence(self, n_queries, rng, t_max):
        """conf[rb, rh] = P(object of a past rb event of s answers (s, rh, ?, t)), training questions before t_max only."""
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

    def add_time(self, t):
        if t != self.t_added:
            raise RuntimeError(f"add_time({t}) called out of order (next expected {self.t_added})")
        for s, r, o, _ in self.C[self.tst[t]:self.tst[t + 1]].tolist():
            self.cellG[(r, self.grp[s])][(self.grp[o], self.role[o])] += 1
            self.cellR[(r, self.role[s])][self.role[o]] += 1
        self.t_added = t + 1

    def features(self, s, rh, t):
        """(candidates, RAW features, UF features). Uses only events with time < t (and the name-cell counters, which
        must have been advanced exactly to t)."""
        if self.t_added != t:
            raise RuntimeError(f"features at t={t} but the name cells are at {self.t_added}")
        NE = self.NE
        h = self.hist(s, t)
        fr = np.zeros((NE, len(FEAT_RAW)), np.float32)
        fu = np.zeros((NE, len(FEAT_UF)), np.float32)
        fu[:, 4] = fu[:, 5] = fu[:, 6] = MISSING_LOGAGE
        if len(h):
            dt = (t - h[:, 3]).astype(np.float64)
            cf = self.conf[h[:, 1], rh]
            w = np.clip(cf * np.exp(-self.lam * dt), 0, 0.999)
            fr[:, 0] = 1 - np.exp(np.bincount(h[:, 2], weights=np.log1p(-w), minlength=NE))
            same = h[:, 1] == rh
            rs = np.bincount(h[same, 2], minlength=NE)
            ra = np.bincount(h[:, 2], minlength=NE)
            fr[:, 1], fr[:, 2] = rs, ra
            last = np.full(NE, np.inf)
            np.minimum.at(last, h[same, 2], dt[same])
            fr[:, 3] = np.log1p(np.minimum(last, 1e4))       # the closure learner's raw cell (sentinel 1e4)
            lasta = np.full(NE, np.inf)
            np.minimum.at(lasta, h[:, 2], dt)
            fr[:, 4] = np.log1p(np.minimum(lasta, 1e4))
            th = np.zeros(NE)
            for x in np.unique(h[-self.hop_k:, 2]):
                g = self.hist(x, t)[-self.hop_k:]
                th += np.bincount(g[:, 2], minlength=NE)
            fr[:, 5] = th
            fr[:, 13] = len(h)
            # ---- unit-free coordinates of the same evidence
            amin = dt.min()
            w0 = np.clip(cf, 0, 0.999)
            fu[:, 0] = 1 - np.exp(np.bincount(h[:, 2], weights=np.log1p(-w0), minlength=NE))
            wp = np.clip(cf * (amin / dt) ** POW, 0, 0.999)
            fu[:, 1] = 1 - np.exp(np.bincount(h[:, 2], weights=np.log1p(-wp), minlength=NE))
            fu[:, 2] = rs / max(1, int(same.sum()))
            fu[:, 3] = ra / len(h)
            # ages as RATIOS to the most recent one (exact in floating point under t -> kappa t for integer kappa)
            if same.any():
                ok = np.isfinite(last)
                fu[ok, 4] = np.log(last[ok] / last[ok].min())
            ok = np.isfinite(lasta)
            fu[ok, 5] = np.log(lasta[ok] / amin)
            objs = np.nonzero(ok)[0]
            rk = np.empty(len(objs))
            rk[np.argsort(lasta[objs], kind="stable")] = np.arange(1, len(objs) + 1)
            fu[objs, 6] = np.log(rk)
            tot = th.sum()
            if tot > 0:
                fu[:, 7] = th / tot
            fu[:, 15] = np.log1p(len(h))
        w = self.C[self.tst[max(0, t - self.W)]:self.tst[t]]
        fr[:, 6] = np.bincount(w[w[:, 1] == rh][:, 2], minlength=NE)
        fr[:, 7] = np.bincount(w[:, 2], minlength=NE)
        n_before = self.tst[t]
        p0, p1 = self.rel_start[rh], self.rel_start[rh + 1]
        pos = self.rel_pos[p0:p1]
        nr_ = np.searchsorted(pos, n_before)
        wr = self.C[pos[max(0, nr_ - NW_REL):nr_], 2]
        if len(wr):
            fu[:, 8] = np.bincount(wr, minlength=NE) / len(wr)
        wa = self.C[max(0, n_before - NW_ANY):n_before, 2]
        if len(wa):
            fu[:, 9] = np.bincount(wa, minlength=NE) / len(wa)
        # ---- candidates: the closure learner's generators without neural ones (rule, two-hop, popularity, history, cells)
        gen = [0, 5, 6]
        k = self.ncand // len(gen)
        parts = [np.argpartition(-fr[:, j], k)[:k] for j in gen] + [np.nonzero(fr[:, 2])[0]]
        cg = self.cellG.get((rh, self.grp[s]))
        if cg:
            top = [a * self.NRo + b for (a, b), _ in cg.most_common(5)]
            parts.append(np.nonzero(np.isin(self.grp * self.NRo + self.role, top))[0][:k])
        sel = np.unique(np.concatenate(parts))
        FR, FU = fr[sel], fu[sel]
        cr = self.cellR.get((rh, self.role[s]), {})
        cg = cg or {}
        g_cnt = np.array([cg.get((self.grp[e], self.role[e]), 0) for e in sel], np.float32)
        r_cnt = np.array([cr.get(self.role[e], 0) for e in sel], np.float32)
        FR[:, 8], FR[:, 9] = g_cnt, r_cnt
        FU[:, 10] = g_cnt / max(1.0, float(sum(cg.values()))) if cg else 0.0
        FU[:, 11] = r_cnt / max(1.0, float(sum(cr.values()))) if cr else 0.0
        if self.lr is not None:
            FU[:, 16] = self.lr[rh, witness_cell(FR, FU)]
            FU[:, 17:21] = self.hr[rh]
        sg = self.grp[sel] == self.grp[s]
        sr = self.role[sel] == self.role[s]
        si = sel == s
        FR[:, 10], FR[:, 11], FR[:, 12] = sg, sr, si
        FU[:, 12], FU[:, 13], FU[:, 14] = sg, sr, si
        return sel, FR, FU


def witness_cell(FR, FU):
    """Exclusive witness cell of each candidate: 0 same-relation repeat (W3), 1 pair seen with another relation (W2),
    2 two-hop only (W1), 3 popular under the relation only, 4 none of these."""
    lev = np.full(len(FR), 4, np.int64)
    lev[FU[:, 8] > 0] = 3
    lev[FR[:, 5] > 0] = 2
    lev[FR[:, 2] > 0] = 1
    lev[FR[:, 1] > 0] = 0
    return lev


def finalize_lr(hits, negs, nq, nneg):
    """Shrunk per-relation log likelihood ratios of the 5 cells, and the relation's hit rates of cells 0-3."""
    P_hit = (hits.sum(0) + 1.0) / (nq.sum() + 5.0)
    P_neg = (negs.sum(0) + 1.0) / (nneg.sum() + 5.0)
    ph = (hits + LR_ALPHA * P_hit) / (nq[:, None] + LR_ALPHA)
    pn = (negs + LR_ALPHA * P_neg) / (nneg[:, None] + LR_ALPHA)
    return (np.log(ph) - np.log(pn)).astype(np.float32), ph[:, :4].astype(np.float32)


def variant_matrix(FR, FU, variant):
    fam, nm = variant.split("_")
    X = (FR if fam == "raw" else (FU[:, :N_UF] if fam == "uf" else FU)).copy()
    cols = "raw" if fam == "raw" else "uf"
    if nm == "nonames":
        X[:, NAME_COLS[cols]] = 0
    elif nm == "norule":
        X[:, RULE_COLS[cols]] = 0
    return X


def rr_tiehalf(sc, yy):
    """Reciprocal rank of the true object among candidates (ties count half); 0 if it is not a candidate."""
    if not yy.any():
        return 0.0
    so = sc[yy == 1][0]
    return 1.0 / (1 + (sc > so).sum() + ((sc == so).sum() - 1) / 2)


def boot_ci(x, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def witness_level(M, s, rh, o, t):
    h = M.hist(s, t)
    if len(h):
        if ((h[:, 2] == o) & (h[:, 1] == rh)).any():
            return 3
        if (h[:, 2] == o).any():
            return 2
        for x in np.unique(h[-M.hop_k:, 2]):
            if (M.hist(x, t)[-M.hop_k:, 2] == o).any():
                return 1
    if M.starts[o + 1] > M.starts[o] and M.A[M.starts[o], 3] < t:
        return 0           # o has appeared before t (as a subject; with inverses that covers objects too)
    return -1              # never seen


# ------------------------------------------------------------------------------------------------- phase A
def sci_cfg(cfg):
    """The settings that change results (the checkpoint interval does not)."""
    return {k: v for k, v in cfg.items() if k != "ckpt_every_min"}


def fit_ranker(X, Y, G, cfg, n_jobs, trees=None, leaves=63, lr=0.05):
    import lightgbm as lgb
    return lgb.LGBMRanker(objective="lambdarank", n_estimators=trees or cfg["trees"], learning_rate=lr, num_leaves=leaves,
                          min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                          random_state=cfg["seed"], verbose=-1, deterministic=True, force_row_wise=True,
                          n_jobs=n_jobs).fit(X, Y, group=G)


def phase_a(D, store, cfg, n_jobs):
    """Rule confidences + 4 in-domain rankers of one dataset. Saved as state/<ds>_A.pkl (restart: read back)."""
    rel = f"state/{D['name']}_A.pkl"
    got = store.load_pickle(rel)
    if got is not None:
        if sci_cfg(got["cfg"]) != sci_cfg(cfg):
            raise RuntimeError(f"{rel} in the bucket was made with another configuration: {got['cfg']}")
        log(f"  {D['name']}: phase A finished earlier, read from the bucket")
        return got
    t0 = time.time()
    R = train_rows(D, cfg)
    t_feat = time.time() - t0
    XR, XU, Y, G = R["XR"], R["XU"], R["Y"], R["G"]
    rankers = {}
    for v in VARIANTS:
        rankers[v] = fit_ranker(variant_matrix(XR, XU, v), Y, G, cfg, n_jobs)
    rankers["uf_tiny"] = fit_ranker(XU[:, :N_UF], Y, G, cfg, n_jobs, trees=TINY[0], leaves=TINY[1], lr=TINY[2])
    out = dict(cfg=cfg, conf=R["conf"], lr=R["lr"], hr=R["hr"], T0=R["T0"], tfirst=R["tfirst"], rankers=rankers, n_train_questions=len(G),
               rows=dict(XU=np.ascontiguousarray(XU[:, :N_UF], dtype=np.float32), Y=Y.astype(np.int8), G=np.asarray(G, np.int64)),
               n_train_rows=int(len(Y)), train_recall=R["recall"],
               timing=dict(features_s=t_feat, fit_s=time.time() - t0 - t_feat))
    store.save_pickle(rel, out)
    log(f"  {D['name']}: phase A done: {len(G)} training questions, {len(Y)} rows, candidate recall "
        f"{out['train_recall']:.3f}; features {t_feat / 60:.1f} min, {len(VARIANTS)} rankers {out['timing']['fit_s'] / 60:.1f} min")
    return out


def train_rows(D, cfg):
    """Rule confidences (training questions before T0) and the ranker's training rows (questions in [T0, tfirst))."""
    rng = np.random.default_rng(cfg["seed"])
    M = WitnessCells(D, cfg)
    tfirst = int(min(M.va[:, 3].min(), M.te[:, 3].min()))
    T0 = int(np.quantile(M.tr[:, 3], cfg["ranker_train_quantile"]))
    M.learn_rule_confidence(cfg["conf_queries"], rng, T0)
    q = M.tr[(M.tr[:, 3] >= T0) & (M.tr[:, 3] < tfirst)]
    q = q[rng.choice(len(q), min(cfg["ranker_queries"], len(q)), replace=False)]
    byt = defaultdict(list)
    for row in q.tolist():
        byt[row[3]].append(row)
    ql = M.tr[M.tr[:, 3] < T0]                      # likelihood-ratio questions: before T0, like the rule confidences
    ql = ql[rng.choice(len(ql), min(cfg["lr_queries"], len(ql)), replace=False)]
    byl = defaultdict(list)
    for row in ql.tolist():
        byl[row[3]].append(row)
    hits, negs = np.zeros((M.NR2, 5)), np.zeros((M.NR2, 5))
    nq, nneg = np.zeros(M.NR2), np.zeros(M.NR2)
    XR, XU, Y, G = [], [], [], []
    n_miss = 0
    for t in range(tfirst):
        if t == T0:
            M.lr, M.hr = finalize_lr(hits, negs, nq, nneg)
        for s, rh, o, _ in byl.get(t, []):
            sel, FR, FU = M.features(s, rh, t)
            filt = M.truth[(s, rh, t)] - {o}
            keep = np.fromiter((c not in filt for c in sel.tolist()), bool, len(sel))
            lev = witness_cell(FR[keep], FU[keep])
            yy = sel[keep] == o
            if yy.any():
                nq[rh] += 1
                hits[rh, lev[yy][0]] += 1
            np.add.at(negs[rh], lev[~yy], 1)
            nneg[rh] += int((~yy).sum())
        for s, rh, o, _ in byt.get(t, []):
            sel, FR, FU = M.features(s, rh, t)
            filt = M.truth[(s, rh, t)] - {o}
            keep = np.fromiter((c not in filt for c in sel.tolist()), bool, len(sel))
            yy = (sel[keep] == o).astype(np.int8)
            n_miss += int(not yy.any())
            XR.append(FR[keep]); XU.append(FU[keep]); Y.append(yy); G.append(len(yy))
        M.add_time(t)
    if M.lr is None:
        raise RuntimeError(f"{D['name']}: the likelihood-ratio table was never finalised (T0={T0}, tfirst={tfirst})")
    return dict(XR=np.vstack(XR), XU=np.vstack(XU), Y=np.concatenate(Y), G=G, conf=M.conf, lr=M.lr, hr=M.hr, T0=T0, tfirst=tfirst,
                recall=1 - n_miss / max(1, len(G)))


# ------------------------------------------------------------------------------------------------- phase B
def phase_b(D, store, cfg, A_all, n_jobs, C=None):
    """Score every test question of D with its own rankers and every source's rankers (unchanged), plus (with C from
    phase_c) the leave-one-graph-out ranker, the tiny in-domain ranker and the channel-weighted scores. Checkpointed."""
    name = D["name"]
    rel_res = f"results/{name}_B.pkl"
    got = store.load_pickle(rel_res)
    if got is not None:
        log(f"  {name}: phase B finished earlier, read from the bucket")
        return got
    A = A_all[name]
    models = {}                         # key "src|variant"
    for v in VARIANTS:
        models[f"{name}|{v}"] = A["rankers"][v]
    for src in SOURCES:
        if src != name and src in A_all:     # every source is present in a full run; test runs may load fewer
            for v in VARIANTS:
                models[f"{src}|{v}"] = A_all[src]["rankers"][v]
    if C is not None:
        models[f"{name}|uf_tiny"] = A["rankers"]["uf_tiny"]
        models["LOGO|uf_names"] = C["logo"]
    for m in models.values():
        m.set_params(n_jobs=n_jobs)
    derived = []
    if C is not None:
        derived = [channel_key(b) for b in C["W"]] + ["lin|uf_names"]
    keys = list(models) + derived
    M = WitnessCells(D, cfg)
    M.conf, M.lr, M.hr = A["conf"], A["lr"], A["hr"]
    tfirst = A["tfirst"]
    rng = np.random.default_rng(cfg["seed"] + 101)
    vsub = set(rng.choice(len(M.va), min(cfg["valid_sub"], len(M.va)), replace=False).tolist())
    tsub = set(rng.choice(len(M.te), min(cfg["test_sub"], len(M.te)), replace=False).tolist())
    t_mid = int(np.median(M.te[:, 3]))
    cert_idx = np.nonzero(M.te[:, 3] == t_mid)[0]
    cert = set(rng.choice(cert_idx, min(cfg["cert_n"], len(cert_idx)), replace=False).tolist())
    # Proposition 3: built from the QUESTIONS only (subjects of the test questions (x, r^-1, ?, t)), never from answers
    NR = D["NR"]
    qset = defaultdict(lambda: defaultdict(set))
    for x, r_, _, t_ in M.te.tolist():
        qset[t_][r_ - NR if r_ >= NR else r_ + NR].add(x)
    byt = defaultdict(list)
    for i, row in enumerate(M.va.tolist()):
        if i in vsub:
            byt[row[3]].append(("valid", i, row))
    for i, row in enumerate(M.te.tolist()):
        byt[row[3]].append(("test", i, row))
    ck_rel = f"ckpt/{name}_B_stream.pkl"
    S = store.load_pickle(ck_rel)
    if S is not None and S["keys"] == keys and sci_cfg(S["cfg"]) == sci_cfg(cfg):
        st = S["state"]
        log(f"  {name}: resuming phase B at step {st['t_next']}/{D['NT']} from the bucket")
    else:
        st = dict(t_next=0, rr={k: np.full(len(M.te), np.nan, np.float32) for k in keys},
                  level=np.full(len(M.te), -9, np.int8), qs_size=np.zeros(len(M.te), np.int32),
                  qs_rr_ranker=np.full(len(M.te), np.nan, np.float32), qs_rr_uniform=np.full(len(M.te), np.nan, np.float32),
                  recall=np.zeros(len(M.te), bool), vsub=[], tsub=[], cert={}, stream_s=0.0)
    for t in range(st["t_next"]):
        M.add_time(t)
    t0 = time.time()
    last_ck = time.time()
    t_start = st["t_next"]
    for t in range(t_start, D["NT"]):
        todo = byt.get(t, [])
        if todo:
            ans_rt = qset.get(t, {})
            rows = []
            for split, i, (s, rh, o, _) in todo:
                sel, FR, FU = M.features(s, rh, t)
                filt = M.truth[(s, rh, t)] - {o}
                keep = np.fromiter((c not in filt for c in sel.tolist()), bool, len(sel))
                rows.append((split, i, s, rh, o, sel[keep], FR[keep], FU[keep], (sel[keep] == o).astype(np.int8), filt))
            FRs = np.vstack([r[6] for r in rows])
            FUs = np.vstack([r[7] for r in rows])
            cuts = np.cumsum([0] + [len(r[8]) for r in rows])
            sc = {k: models[k].predict(variant_matrix(FRs, FUs, k.split("|")[1])) for k in models}
            if C is not None:
                Pq = (channel_phi(FUs[:, :N_UF]) - C["mu"]) / C["sd"]
                for b, (pw, sm, ss) in C["W"].items():
                    sc[channel_key(b)] = pw[0] * (sc[b] - sm) / ss + Pq @ pw[1:]
                sc["lin|uf_names"] = Pq @ C["lin"]
            own = f"{name}|uf_names"
            for j, (split, i, s, rh, o, sel, FR, FU, yy, filt) in enumerate(rows):
                a, b = cuts[j], cuts[j + 1]
                if split == "valid":
                    st["vsub"].append(dict(i=i, y=yy, sc={k: sc[k][a:b].astype(np.float32) for k in keys if k.startswith(name + "|")}))
                    continue
                for k in keys:
                    st["rr"][k][i] = rr_tiehalf(sc[k][a:b], yy)
                st["recall"][i] = bool(yy.any())
                st["level"][i] = witness_level(M, s, rh, o, t)
                # query-set audit: candidates restricted to the answers of (., rh, ., t), filtered
                Cq = ans_rt.get(rh, set()) - filt
                if o not in Cq:
                    raise RuntimeError(f"{name}: Proposition 3 violated at test question {i} {(s, rh, o, t)}: the answer is "
                                       f"not a subject of the inverse questions of that day (data or code error)")
                n_c = len(Cq)
                st["qs_size"][i] = n_c
                st["qs_rr_uniform"][i] = sum(1.0 / k for k in range(1, n_c + 1)) / n_c
                inC = np.fromiter((c in Cq for c in sel.tolist()), bool, len(sel))
                s_own = sc[own][a:b]
                if yy.any():
                    so = s_own[yy == 1][0]
                    m_ = inC
                    st["qs_rr_ranker"][i] = 1.0 / (1 + (s_own[m_] > so).sum() + ((s_own[m_] == so).sum() - 1) / 2)
                else:
                    n_in, n_out = int(inC.sum()), n_c - int(inC.sum())
                    st["qs_rr_ranker"][i] = 1.0 / (1 + n_in + (n_out - 1) / 2)
                if i in tsub:
                    st["tsub"].append(dict(i=i, y=yy, sc={k: sc[k][a:b].astype(np.float32) for k in keys}))
                if i in cert:
                    st["cert"][i] = sc[own][a:b].astype(np.float32)
        M.add_time(t)
        if t % 50 == 0:
            done = np.isfinite(st["rr"][keys[0]]).sum()
            el = st["stream_s"] + time.time() - t0
            log(f"    {name} step {t}/{D['NT']}: {done}/{len(M.te)} test questions scored, {el / 60:.1f} min")
        if time.time() - last_ck > cfg["ckpt_every_min"] * 60 and t + 1 < D["NT"]:
            st["t_next"] = t + 1
            st["stream_s"] += time.time() - t0
            t0 = time.time()
            store.save_pickle(ck_rel, dict(keys=keys, cfg=cfg, state=st))
            last_ck = time.time()
    st["stream_s"] += time.time() - t0
    if not np.isfinite(st["rr"][keys[0]]).all():
        raise RuntimeError(f"{name}: {int((~np.isfinite(st['rr'][keys[0]])).sum())} test questions were not scored")
    # ---- batch-independence certificate: the same questions scored alone, with a fresh state, must match exactly
    M2 = WitnessCells(D, cfg)
    M2.conf, M2.lr, M2.hr = A["conf"], A["lr"], A["hr"]
    for t in range(t_mid):
        M2.add_time(t)
    max_diff = 0.0
    for i, ref in st["cert"].items():
        s, rh, o, t = M.te[i].tolist()
        sel, FR, FU = M2.features(s, rh, t)
        filt = M2.truth[(s, rh, t)] - {o}
        keep = np.fromiter((c not in filt for c in sel.tolist()), bool, len(sel))
        alone = models[f"{name}|uf_names"].predict(variant_matrix(FR[keep], FU[keep], "uf_names")).astype(np.float32)
        if alone.shape != ref.shape:
            raise RuntimeError(f"{name}: certificate question {i} has {len(alone)} candidates alone vs {len(ref)} in the batch")
        max_diff = max(max_diff, float(np.abs(alone - ref).max()))
    out = dict(dataset=name, keys=keys, rr=st["rr"], level=st["level"], recall=st["recall"], qs_size=st["qs_size"],
               qs_rr_ranker=st["qs_rr_ranker"], qs_rr_uniform=st["qs_rr_uniform"], vsub=st["vsub"], tsub=st["tsub"],
               cert_n=len(st["cert"]), cert_max_abs_diff=max_diff, NE=M.NE, n_test=len(M.te), stream_s=st["stream_s"],
               resumed_from=t_start)
    store.save_pickle(rel_res, out)
    log(f"  {name}: phase B done in {st['stream_s'] / 60:.1f} min; own uf_names test MRR "
        f"{100 * np.mean(st['rr'][f'{name}|uf_names']):.2f}; certificate max |diff| {max_diff:.1e} on {len(st['cert'])} questions")
    return out


# ------------------------------------------------------------------------------------------------- phase C
# Leave-one-graph-out (LOGO) ranker and per-graph CHANNEL weights. The universal ranker s_U is trained on the unit-free
# rows of every OTHER graph. On the target, only ~20 numbers are fitted, on the target's own TRAINING rows (never valid
# or test): z = a * standardised(s_U) + beta . phi(x), where phi = witness-cell one-hots, square-root shares, capped
# log age ratios, a seen flag and the binary cells. Listwise softmax likelihood, L2 = CH_L2 x (questions with an answer).
_CH_SH, _CH_AG, _CH_BI = [2, 3, 7, 8, 9, 10, 11], [4, 5, 6], [12, 13, 14]


def channel_key(base):
    src, v = base.split("|")
    return f"{src}+c|{v}"


def channel_phi(X):
    """20 channel features of unit-free rows X (n, 16)."""
    c = np.full(len(X), 4)
    c[X[:, 8] > 0] = 3
    c[X[:, 7] > 0] = 2
    c[X[:, 3] > 0] = 1
    c[X[:, 2] > 0] = 0
    ag = X[:, _CH_AG]
    seen = ag < 49
    return np.hstack([np.eye(5)[c][:, :4], np.sqrt(np.clip(X[:, _CH_SH], 0, None)), np.where(seen, np.minimum(ag, 15), 15),
                      seen, X[:, _CH_BI]]).astype(np.float64)


def fit_channels(A, Y, G):
    """Listwise softmax weights for design A (rows, k) over question groups G; returns the weight vector."""
    from scipy.optimize import minimize
    Y = Y.astype(np.float64)
    cuts = np.r_[0, np.cumsum(G)]
    has = np.add.reduceat(Y, cuts[:-1]) > 0
    hasr = np.repeat(has, G)
    L2 = CH_L2 * has.sum()

    def nll(p):
        z = A @ p
        zmax = np.maximum.reduceat(z, cuts[:-1])
        e = np.exp(z - np.repeat(zmax, G))
        Z = np.add.reduceat(e, cuts[:-1])
        w = e / np.repeat(Z, G) * hasr
        ll = (z * Y).sum() - (np.log(Z) + zmax)[has].sum()
        return -ll + 0.5 * L2 * (p @ p), -(A.T @ (Y - w)) + L2 * p
    r = minimize(nll, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    return r.x


def phase_c(name, store, cfg, A_all, n_jobs):
    """LOGO ranker for target `name` and the channel weights of its bases (own, LOGO, GDELT). state/<name>_C.pkl."""
    rel = f"state/{name}_C.pkl"
    got = store.load_pickle(rel)
    if got is not None:
        if sci_cfg(got["cfg"]) != sci_cfg(cfg):
            raise RuntimeError(f"{rel} in the bucket was made with another configuration: {got['cfg']}")
        log(f"  {name}: phase C finished earlier, read from the bucket")
        return got
    t0 = time.time()
    srcs = [d for d in A_all if d != name and d not in LOGO_EXCLUDE.get(name, set())]
    X = np.vstack([A_all[d]["rows"]["XU"] for d in srcs])
    Y = np.concatenate([A_all[d]["rows"]["Y"] for d in srcs])
    G = np.concatenate([A_all[d]["rows"]["G"] for d in srcs])
    logo = fit_ranker(X, Y, G, cfg, n_jobs)
    del X, Y, G
    t_logo = time.time() - t0
    R = A_all[name]["rows"]
    XT, YT, GT = R["XU"], R["Y"], R["G"]
    P = channel_phi(XT)
    mu, sd = P.mean(0), P.std(0) + 1e-9
    P = (P - mu) / sd
    bases = {f"{name}|uf_names": A_all[name]["rankers"]["uf_names"], "LOGO|uf_names": logo}
    if name != MAIN_SOURCE and MAIN_SOURCE in A_all:
        bases[f"{MAIN_SOURCE}|uf_names"] = A_all[MAIN_SOURCE]["rankers"]["uf_names"]
    W = {}
    for b, m in bases.items():
        m.set_params(n_jobs=n_jobs)
        s = m.predict(XT)
        sm, ss = float(s.mean()), float(s.std() + 1e-12)
        W[b] = (fit_channels(np.hstack([((s - sm) / ss)[:, None], P]), YT, GT), sm, ss)
    lin = fit_channels(P, YT, GT)
    out = dict(cfg=cfg, sources=srcs, logo=logo, W=W, lin=lin, mu=mu, sd=sd,
               timing=dict(logo_fit_s=t_logo, channels_s=time.time() - t0 - t_logo))
    store.save_pickle(rel, out)
    log(f"  {name}: phase C done: LOGO ranker on {', '.join(srcs)} ({t_logo / 60:.1f} min); channel weights for "
        f"{', '.join(W)} + linear ({out['timing']['channels_s'] / 60:.1f} min); a = "
        + ", ".join(f"{b.split('|')[0]} {w[0][0]:.2f}" for b, w in W.items()))
    return out


def report_channels(R):
    """Section for the LOGO / channel-weight / capacity results, with the two tests fixed before the run."""
    mrr = R["mrr"]
    ds_all = [d for d in ["ICEWS14", "ICEWS18", "ICEWS05-15", "GDELT", "YAGO", "WIKI"] if d in mrr and "LOGO|uf_names" in mrr[d]]
    L = ["## Leave-one-graph-out transfer with per-graph channel weights, and the capacity test", "",
         "`LOGO`: one ranker trained on every OTHER graph (ICEWS14 and ICEWS05-15 never serve each other), applied "
         "unchanged. `+c`: the same ranker plus about 20 channel weights fitted on the target's TRAINING rows only. "
         "`lin`: the 20 channel weights alone. `tiny`: an in-domain ranker of 100 trees x 4 leaves. `own+c` uses "
         "in-sample training scores and is shown only for reference.", "",
         "| target | own (400x63) | own tiny (100x4) | LOGO | LOGO + c | GDELT | GDELT + c | lin (20 weights) | own + c (in-sample) |",
         "|---|---|---|---|---|---|---|---|---|"]
    g = lambda d, k: "-" if k not in mrr[d] else f"{mrr[d][k]:.2f}"
    for d in ds_all:
        L.append(f"| {d} | {g(d, f'{d}|uf_names')} | {g(d, f'{d}|uf_tiny')} | {g(d, 'LOGO|uf_names')} | {g(d, 'LOGO+c|uf_names')} "
                 f"| {g(d, 'GDELT|uf_names')} | {g(d, 'GDELT+c|uf_names')} | {g(d, 'lin|uf_names')} | {g(d, f'{d}+c|uf_names')} |")
    t5 = [d for d in TARGETS5 if d in ds_all]
    gap = {d: mrr[d][f"{d}|uf_names"] - mrr[d]["LOGO+c|uf_names"] for d in t5}
    n1 = sum(x <= 1.0 for x in gap.values())
    cap = {d: mrr[d][f"{d}|uf_names"] - mrr[d][f"{d}|uf_tiny"] for d in ds_all}
    n2 = sum(x <= 0.5 for x in cap.values())
    L += ["", "Tests fixed before this run (run log #137):",
          f"- **KT1c** LOGO + channel weights within 1.0 of in-domain on >= 3 of 5 targets: {n1}/{len(t5)} -> "
          f"**{'PASS' if n1 >= 3 else 'FAIL'}**; gaps " + ", ".join(f"{d} {x:+.2f}" for d, x in gap.items()),
          f"- **KCAP** tiny (100x4) within 0.5 of the 400x63 ranker on >= 4 of 6 datasets: {n2}/{len(ds_all)} -> "
          f"**{'PASS' if n2 >= 4 else 'FAIL'}**; gaps " + ", ".join(f"{d} {x:+.2f}" for d, x in cap.items()), ""]
    R.setdefault("verdict", {})["KT1c"] = dict(gaps=gap, n_within_1=n1, passed=n1 >= 3)
    R["verdict"]["KCAP"] = dict(gaps=cap, n_within_half=n2, passed=n2 >= 4)
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------- analysis
TAUS = np.exp(np.linspace(np.log(0.05), np.log(50), 61))


def fit_tau(vsub, key):
    """Softmax temperature of one ranker on its home valid subsample (max log-likelihood of the answer)."""
    ll = np.zeros(len(TAUS))
    n = 0
    for q in vsub:
        if not q["y"].any():
            continue
        f = q["sc"][key].astype(np.float64)
        a = f[q["y"] == 1][0]
        z = TAUS[:, None] * f[None, :]
        mx = z.max(1, keepdims=True)
        ll += TAUS * a - (mx[:, 0] + np.log(np.exp(z - mx).sum(1)))
        n += 1
    return float(TAUS[int(np.argmax(ll))]), n


def gap_bound_one(fs, ft, y, tau_s=1.0, tau_t=1.0, q_lo=None):
    """Theorem 2 for one question. fs, ft: source and in-domain scores on the same candidates, y: answer indicator.
    delta = tau_t ft - tau_s fs; eps = (max delta - min delta) / 2, or half the q_lo..1-q_lo quantile range when q_lo
    is given (then it is a prediction, not a guarantee). Every candidate e with g(e) = tau_s (fs(e) - fs(a)) > 2 eps
    stays above the answer under ft, so rank_t(a) >= 1 + U and RR_t - RR_s <= 1 / (1 + U) - RR_s.
    Returns (bound, measured RR_t - RR_s)."""
    if not y.any():
        return 0.0, 0.0
    fs, ft = fs.astype(np.float64), ft.astype(np.float64)
    d = tau_t * ft - tau_s * fs
    eps = 0.5 * (d.max() - d.min()) if q_lo is None else 0.5 * (np.quantile(d, 1 - q_lo) - np.quantile(d, q_lo))
    ia = int(np.nonzero(y == 1)[0][0])
    g = tau_s * (fs - fs[ia])
    g[ia] = -np.inf
    tol = 1e-9 * (1.0 + np.abs(tau_s * fs).max() + np.abs(tau_t * ft).max())   # floating-point safety margin
    U = int((g > 2 * eps + tol).sum())
    rr_s = rr_tiehalf(fs, y)
    return 1.0 / (1 + U) - rr_s, rr_tiehalf(ft, y) - rr_s


def gap_predictor(tsub, k_src, k_tgt, tau_s, tau_t):
    """Theorem 2 on the test subsample: predicted gap (eps from the 10-90% range of delta), guaranteed bound (eps from
    the full range), measured gap, and the fraction of questions where measured <= guaranteed bound (must be 1)."""
    pred, bound, meas = [], [], []
    for q in tsub:
        fs, ft, y = q["sc"][k_src], q["sc"][k_tgt], q["y"]
        p, m = gap_bound_one(fs, ft, y, tau_s, tau_t, q_lo=0.1)
        b, _ = gap_bound_one(fs, ft, y, tau_s, tau_t)
        pred.append(p); bound.append(b); meas.append(m)
    meas, bound = np.array(meas), np.array(bound)
    return float(np.mean(pred)), float(bound.mean()), float(meas.mean()), float(np.mean(meas <= bound))


def spearman(x, y):
    from scipy.stats import spearmanr
    if len(x) < 3:
        return float("nan"), float("nan")
    r = spearmanr(x, y)
    return float(r.statistic if hasattr(r, "statistic") else r.correlation), float(r.pvalue)


def analyse(B_all, A_all):
    """All tables and the pre-registered verdicts from the per-question arrays."""
    R = dict(mrr={}, ci={}, gap={}, tau={}, levels={}, qs={}, cert={}, recall={}, timing={})
    for ds, B in B_all.items():
        R["mrr"][ds] = {k: float(100 * np.mean(v)) for k, v in B["rr"].items()}
        R["recall"][ds] = float(np.mean(B["recall"]))
        R["cert"][ds] = dict(n=B["cert_n"], max_abs_diff=B["cert_max_abs_diff"])
        R["timing"][ds] = dict(phase_b_min=B["stream_s"] / 60, phase_a_min=sum(A_all[ds]["timing"].values()) / 60)
        own = f"{ds}|{MAIN_VARIANT}"
        R["ci"][ds] = {}
        for k in B["rr"]:
            if k != own and k.endswith(MAIN_VARIANT):
                d = 100 * (B["rr"][k].astype(np.float64) - B["rr"][own])
                R["ci"][ds][k] = dict(diff=float(d.mean()), ci95=boot_ci(d))
        lv = B["level"]
        R["levels"][ds] = {}
        for L, nm in ((3, "W3"), (2, "W2"), (1, "W1"), (0, "W0"), (-1, "Wn")):
            m = lv == L
            if m.any():
                R["levels"][ds][nm] = dict(share=float(m.mean()), **{k: float(100 * B["rr"][k][m].mean()) for k in B["rr"]
                                                                     if k.endswith(MAIN_VARIANT)})
        R["qs"][ds] = dict(mean_set=float(B["qs_size"].mean()), median_set=float(np.median(B["qs_size"])), NE=B["NE"],
                           mean_set_frac=float(B["qs_size"].mean() / B["NE"]),
                           mrr_uniform_in_set=float(100 * np.nanmean(B["qs_rr_uniform"])),
                           mrr_ranker_in_set=float(100 * np.nanmean(B["qs_rr_ranker"])),
                           mrr_ranker=float(100 * np.mean(B["rr"][own])))
    for ds, B in B_all.items():
        for v in VARIANTS:
            R["tau"][f"{ds}|{v}"] = fit_tau(B["vsub"], f"{ds}|{v}")[0]
    for ds, B in B_all.items():
        for src in SOURCES:
            if src == ds or src not in B_all:
                continue
            for v in VARIANTS:
                ks, kt = f"{src}|{v}", f"{ds}|{v}"
                p, b, m, frac = gap_predictor(B["tsub"], ks, kt, R["tau"][ks], R["tau"][kt])
                R["gap"][f"{src}->{ds}|{v}"] = dict(pred=100 * p, bound=100 * b, meas_sub=100 * m, bound_holds_frac=frac,
                                                    meas_full=R["mrr"][ds][kt] - R["mrr"][ds][ks])
    R["verdict"] = verdicts(R)
    return R


def verdicts(R):
    V = {}
    mrr = R["mrr"]
    tg = [d for d in TARGETS5 if d in mrr and f"{MAIN_SOURCE}|{MAIN_VARIANT}" in mrr[d]]
    gaps = {d: mrr[d][f"{d}|{MAIN_VARIANT}"] - mrr[d][f"{MAIN_SOURCE}|{MAIN_VARIANT}"] for d in tg}
    n1 = sum(g <= 1.0 for g in gaps.values())
    V["KT1"] = dict(gaps=gaps, n_within_1=n1, n=len(tg), passed=n1 >= 3)
    beat = {d: mrr[d][f"{MAIN_SOURCE}|{MAIN_VARIANT}"] - POSTRA_FROM_GDELT[d] for d in POSTRA_FROM_GDELT if d in tg}
    V["KT2"] = dict(margin_over_POSTRA=beat, n_beat=sum(x > 0 for x in beat.values()), n=len(beat),
                    passed=sum(x > 0 for x in beat.values()) >= 3)
    pairs = [(k, g) for k, g in R["gap"].items() if k.endswith("|" + MAIN_VARIANT)]
    rho, p = spearman([g["pred"] for _, g in pairs], [g["meas_full"] for _, g in pairs])
    V["KT3"] = dict(n_pairs=len(pairs), spearman=rho, p=p,
                    bound_holds_min=min([g["bound_holds_frac"] for _, g in pairs], default=float("nan")),
                    passed=bool(len(pairs) >= 5 and rho >= 0.7))
    kt4 = {}
    for d in ("YAGO", "WIKI"):
        if d in mrr and f"{MAIN_SOURCE}|uf_names" in mrr[d]:
            kt4[d] = mrr[d][f"{MAIN_SOURCE}|uf_names"] - mrr[d][f"{MAIN_SOURCE}|raw_names"]
    V["KT4"] = dict(uf_minus_raw=kt4, passed=bool(len(kt4) == 2 and all(x >= 2.0 for x in kt4.values())))
    ice = [gaps[d] for d in ("ICEWS14", "ICEWS18", "ICEWS05-15") if d in gaps]
    yw = [gaps[d] for d in ("YAGO", "WIKI") if d in gaps]
    V["KT5"] = dict(mean_gap_icews=float(np.mean(ice)) if ice else None, mean_gap_yago_wiki=float(np.mean(yw)) if yw else None,
                    passed=bool(ice and yw and np.mean(yw) > np.mean(ice)))
    V["KQ"] = dict(cert_all_zero=all(c["max_abs_diff"] == 0.0 for c in R["cert"].values()))
    return V


def report(R):
    L = ["# Witness transfer: one ranker trained on one graph, applied unchanged to every other graph", "",
         "Test MRR x100 (time-aware filtered, ties count half). `src|variant`: a ranker trained on `src` only. "
         "Nothing is fitted on the target. uf = unit-free witness coordinates; raw = the closure learner's cells in "
         "each dataset's own units; names/nonames = with or without the name cells.", ""]
    V = R["verdict"]
    L += ["## Pre-registered verdicts (run log #132)", ""]
    k1 = V["KT1"]
    L.append(f"- **KT1 transfer** (GDELT ranker within 1.0 of the in-domain ranker on >= 3 of 5 targets): "
             f"{k1['n_within_1']}/{k1['n']} -> **{'PASS' if k1['passed'] else 'FAIL'}**; gaps "
             + ", ".join(f"{d} {g:+.2f}" for d, g in k1["gaps"].items()))
    k2 = V["KT2"]
    L.append(f"- **KT2 versus POSTRA zero-shot from GDELT** (beat on >= 3 of 4): {k2['n_beat']}/{k2['n']} -> "
             f"**{'PASS' if k2['passed'] else 'FAIL'}**; margins " + ", ".join(f"{d} {x:+.2f}" for d, x in k2["margin_over_POSTRA"].items()))
    k3 = V["KT3"]
    L.append(f"- **KT3 Theorem-2 margin statistic orders the gaps** (Spearman >= 0.7 over source->target pairs): rho = {k3['spearman']:.2f} "
             f"(p = {k3['p']:.3g}, {k3['n_pairs']} pairs) -> **{'PASS' if k3['passed'] else 'FAIL'}**; the guaranteed bound held on "
             f"a fraction >= {k3['bound_holds_min']:.4f} of questions in every pair")
    k4 = V["KT4"]
    L.append(f"- **KT4 unit invariance** (uf beats raw by >= 2 on YAGO and WIKI, GDELT source): "
             + ", ".join(f"{d} {x:+.2f}" for d, x in k4["uf_minus_raw"].items()) + f" -> **{'PASS' if k4['passed'] else 'FAIL'}**")
    k5 = V["KT5"]
    _f = lambda x: "-" if x is None else f"{x:+.2f}"
    L.append(f"- **KT5 failure sites** (gap larger on YAGO/WIKI than on ICEWS): mean gap ICEWS {_f(k5['mean_gap_icews'])}, "
             f"YAGO/WIKI {_f(k5['mean_gap_yago_wiki'])} -> **{'PASS' if k5['passed'] else 'FAIL'}**")
    L.append(f"- **KQ batch independence**: scores of questions scored alone equal the batch scores exactly: "
             f"**{'YES' if V['KQ']['cert_all_zero'] else 'NO'}** ({', '.join(f'{d} max diff {c['max_abs_diff']:.1e}' for d, c in R['cert'].items())})")
    L += ["", "## Main table", ""]
    ds_all = [d for d in ["ICEWS14", "ICEWS18", "ICEWS05-15", "GDELT", "YAGO", "WIKI"] if d in R["mrr"]]
    SHOW = ("uf_names", "uf_nonames", "uf_norule", "raw_names")
    cols = [f"in-domain {v}" for v in SHOW] + \
           [f"{s}->: {v}" for s in SOURCES for v in SHOW] + \
           ["POSTRA (GDELT->)", "closure no-neural (earlier)", "closure full (earlier)"]
    L.append("| target | " + " | ".join(cols) + " |")
    L.append("|---" * (len(cols) + 1) + "|")
    for d in ds_all:
        m = R["mrr"][d]
        row = [m.get(f"{d}|{v}") for v in SHOW]
        for s in SOURCES:
            for v in SHOW:
                row.append(None if s == d else m.get(f"{s}|{v}"))
        row += [POSTRA_FROM_GDELT.get(d), CLOSURE_EVENTS["no_neural"].get(d), CLOSURE_EVENTS["full"].get(d)]
        L.append(f"| {d} | " + " | ".join("-" if x is None else f"{x:.2f}" for x in row) + " |")
    L += ["", "Candidate recall (answer among the candidates): " + ", ".join(f"{d} {R['recall'][d]:.3f}" for d in ds_all), ""]
    L += ["## Transfer minus in-domain (uf_names), paired bootstrap 95% CI", "", "| target | source | diff | 95% CI |", "|---|---|---|---|"]
    for d in ds_all:
        for k, c in R["ci"][d].items():
            L.append(f"| {d} | {k.split('|')[0]} | {c['diff']:+.2f} | [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] |")
    L += ["", "## Per witness level (test MRR x100, uf_names rankers)", ""]
    for d in ds_all:
        parts = []
        for nm, x in R["levels"][d].items():
            ks = [k for k in x if "|" in k]
            parts.append(f"{nm} ({100 * x['share']:.0f}%): " + ", ".join(f"{k.split('|')[0]} {x[k]:.1f}" for k in ks))
        L.append(f"- {d}: " + "; ".join(parts))
    L += ["", "## Theorem 2: margin statistic vs measured transfer gap (in-domain minus transfer, MRR points)", "",
          "The margin statistic is the Theorem-2 bound evaluated at a typical residual (half the 10-90% range of delta); "
          "it is an upper-bound-type quantity, so only its ORDER across pairs is tested (KT3). The guaranteed bound "
          "(full range of delta) must hold on every question.", "",
          "| pair | variant | margin statistic | guaranteed bound | measured (subsample) | measured (all test) | bound held |",
          "|---|---|---|---|---|---|---|"]
    for k, g in R["gap"].items():
        p, v = k.split("|")
        L.append(f"| {p} | {v} | {g['pred']:.2f} | {g['bound']:.2f} | {g['meas_sub']:+.2f} | {g['meas_full']:+.2f} | {g['bound_holds_frac']:.4f} |")
    L += ["", "## Proposition 3: the question set reveals the answer set", "",
          "For a test question (s, r, ?, t), the inverse questions (o', r^-1, ?, t) asked on the same day name every answer "
          "of relation r on that day. A model that reads the day's batch can restrict its candidates to that set.", "",
          "| dataset | entities | mean set size | median | share of entities | MRR uniform in set | MRR our ranker in set | MRR our ranker (honest) |",
          "|---|---|---|---|---|---|---|---|"]
    for d in ds_all:
        q = R["qs"][d]
        L.append(f"| {d} | {q['NE']} | {q['mean_set']:.1f} | {q['median_set']:.0f} | {100 * q['mean_set_frac']:.2f}% | "
                 f"{q['mrr_uniform_in_set']:.2f} | {q['mrr_ranker_in_set']:.2f} | {q['mrr_ranker']:.2f} |")
    L += ["", "## Calibration temperatures (home valid subsample) and timing", ""]
    L.append(", ".join(f"{k} {v:.3g}" for k, v in R["tau"].items()))
    L.append("")
    L.append(", ".join(f"{d}: phase A {t['phase_a_min']:.1f} min, phase B {t['phase_b_min']:.1f} min" for d, t in R["timing"].items()))
    return "\n".join(L) + "\n"
'''
    _dir = os.path.join(WORK, "code")
    os.makedirs(_dir, exist_ok=True)
    with open(os.path.join(_dir, "wt_lib.py"), "w") as _f:
        _f.write(WT_SRC)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    sys.modules.pop("wt_lib", None)
    wt = importlib.import_module("wt_lib")
    print(f"library loaded: wt_lib {len(WT_SRC.splitlines())} lines", flush=True)
    return (wt,)


@app.cell
def _(WORK, os, wt):
    # ---- BUCKET: set HF_BUCKET and HF_TOKEN, or the *_LOCAL_BUCKET folder below. ---------------
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _local = os.environ.get("WT_LOCAL_BUCKET")   # a folder to use instead of a bucket
    STORE = wt.Store(WORK, os.environ["HF_BUCKET"], os.environ["HF_TOKEN"], "witness_transfer_seed1",
                     local_dir=os.path.abspath(_local) if _local else None)
    wt.set_logfile(STORE.lpath("logs/run.log"))
    STORE.probe()
    wt.log(f"bucket {'(local test folder)' if _local else os.environ['HF_BUCKET']}/witness_transfer_seed1: write, list and delete OK")
    return (STORE,)


@app.cell
def _(WORK, os, wt):
    # ---- DATA AND PREFLIGHT ------------------------------------------------------------------------------------------
    CFG = dict(wt.CFG)
    CFG['seed'] = 1   # seed-1 replicate (seed 0 = the first run)
    if os.environ.get("WT_CKPT_MIN"):        # test hook: checkpoint more often
        CFG["ckpt_every_min"] = float(os.environ["WT_CKPT_MIN"])
    if os.environ.get("WT_TEST_SMALL"):      # test hook: small rankers for code tests on synthetic data
        CFG.update(trees=40, ranker_queries=3000, conf_queries=5000, valid_sub=400, test_sub=300, cert_n=40)
    DATASETS = ["GDELT", "ICEWS18", "YAGO", "ICEWS14", "ICEWS05-15", "WIKI"]
    if os.environ.get("WT_DATASETS"):         # test hook: a subset of datasets
        DATASETS = os.environ["WT_DATASETS"].split(",")
    RAW = wt.fetch_data(os.path.join(WORK, "data"))
    DATA = {}
    for _ds in DATASETS:
        _D = wt.load_dataset(RAW, _ds)
        _sp = _D["splits"]
        if not (_sp["train"][:, 3].max() < _sp["valid"][:, 3].min() <= _sp["valid"][:, 3].max() < _sp["test"][:, 3].min()):
            raise ValueError(f"{_ds}: the splits are not chronological; the protocol assumes they are")
        DATA[_ds] = _D
        wt.log(f"{_ds}: {_D['NE']} entities, {_D['NR']} relations, {_D['NT']} time steps, "
               f"{len(_sp['train'])}/{len(_sp['valid'])}/{len(_sp['test'])} train/valid/test facts")
    wt.log("preflight OK: all six datasets load and are chronological")
    return CFG, DATA, DATASETS


@app.cell
def _(CFG, DATA, DATASETS, N_JOBS, STORE, gc, resource, wt):
    # ---- PHASE A: in-domain rankers of every dataset (the sources come first) ---------------------------------------
    A_ALL = {}
    for _ds in DATASETS:
        A_ALL[_ds] = wt.phase_a(DATA[_ds], STORE, CFG, N_JOBS)
        STORE.put("logs/run.log")
        gc.collect()
    wt.log(f"phase A complete; peak RAM so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    return (A_ALL,)


@app.cell
def _(A_ALL, CFG, DATASETS, N_JOBS, STORE, gc, resource, wt):
    # ---- PHASE C: leave-one-graph-out ranker and per-graph channel weights (target TRAINING rows only) ----------------
    C_ALL = {}
    for _ds in DATASETS:
        C_ALL[_ds] = wt.phase_c(_ds, STORE, CFG, A_ALL, N_JOBS)
        STORE.put("logs/run.log")
        gc.collect()
    wt.log(f"phase C complete; peak RAM so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    return (C_ALL,)


@app.cell
def _(A_ALL, CFG, C_ALL, DATA, DATASETS, N_JOBS, STORE, gc, os, resource, time, wt):
    # ---- PHASE B: every test question scored by every ranker (own, sources, LOGO, tiny, channel-weighted) -------------
    B_ALL = {}
    _order = [d for d in ["ICEWS14", "YAGO", "WIKI", "ICEWS05-15", "ICEWS18", "GDELT"] if d in DATASETS]
    if os.environ.get("WT_B_DATASETS"):       # test hook: score only these
        _order = os.environ["WT_B_DATASETS"].split(",")
    for _ds in _order:
        _t0 = time.time()
        B_ALL[_ds] = wt.phase_b(DATA[_ds], STORE, CFG, A_ALL, N_JOBS, C=C_ALL[_ds])
        _m = {k: 100 * float(v.mean()) for k, v in B_ALL[_ds]["rr"].items() if k.endswith("uf_names")}
        wt.log(f"{_ds}: " + ", ".join(f"{k} {v:.2f}" for k, v in _m.items()) +
               f"; peak RAM so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
        STORE.put("logs/run.log")
        gc.collect()
    return (B_ALL,)


@app.cell
def _(A_ALL, B_ALL, STORE, mo, os, wt, zipfile):
    # ---- ANALYSIS, REPORT and ZIP -------------------------------------------------------------------------------------
    R = wt.analyse(B_ALL, A_ALL)
    _CH = wt.report_channels(R)
    STORE.save_json("results/summary.json", R)
    REPORT = wt.report(R).replace("## Pre-registered verdicts", _CH + "\n## Pre-registered verdicts", 1)
    _p = STORE.lpath("reports/REPORT.md")
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(REPORT)
    STORE.put("reports/REPORT.md")
    STORE.put("logs/run.log")
    _z = STORE.lpath("exports/witness_transfer_results.zip")
    os.makedirs(os.path.dirname(_z), exist_ok=True)
    _root = STORE.lpath("")
    with zipfile.ZipFile(_z, "w", zipfile.ZIP_DEFLATED) as _zf:
        for _rel in ("results/summary.json", "reports/REPORT.md", "logs/run.log"):
            _zf.write(os.path.join(_root, *_rel.split("/")), _rel)
    STORE.put("exports/witness_transfer_results.zip")
    if "witness_transfer_seed1/exports/witness_transfer_results.zip" not in STORE.listing("witness_transfer_seed1/exports"):
        raise RuntimeError("the results zip was written locally but is not listed in the bucket after upload")
    wt.log("report and zip uploaded: witness_transfer_seed1/reports/REPORT.md, witness_transfer_seed1/exports/witness_transfer_results.zip")
    with open(_z, "rb") as _f:
        _dl = mo.download(_f.read(), filename="witness_transfer_results.zip", label="Download the results zip")
    mo.vstack([_dl, mo.md(REPORT)])
    return


if __name__ == "__main__":
    app.run()
