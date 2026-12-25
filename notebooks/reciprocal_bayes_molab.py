# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "huggingface_hub>=1.5",
# ]
# ///
# Reciprocal Bayes forecasting (CPU): does the reverse route P(s | o, r^-1) add to the 4-seed ensemble? No buttons, no
# time limit, no retries. Every result goes to the Hugging Face bucket.

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Reciprocal Bayes forecasting: a second, exact route to every answer (CPU, 5 datasets)

    **Idea.** For an event (s, r, o, t), Bayes' rule gives
    P(o | s, r) = P(s | o, r⁻¹) · P(o active as subject of r⁻¹) / P(s | r).
    The last factor is the same for every candidate o. So the forward question "what does s do next?" can also be
    answered in reverse: "among o's partners under r⁻¹, how special is s, and how active is o?" The forward route reads
    s's history; the reverse route reads o's history. Their errors are partly independent, so combining them should
    cut the error of either alone. The method is borrowed from k-reciprocal re-ranking (person re-identification) and
    reciprocal recommenders. In TKG forecasting, reverse questions are used in training but never as a test-time
    Bayes route.

    **What runs** (ICEWS14, ICEWS18, ICEWS05-15, YAGO, WIKI; GDELT has no candidate dumps):
    - Forward route: the 4-seed closure-learner ensemble (z-scores) and the forward witness process.
    - Reverse route: the witness process at the reverse question (o, r⁻¹, ?, t) for the one target s. It uses the
      parameters already fitted on train (`witness_process/state`).
    - Variants:
      - V0: the ensemble.
      - V1: + forward process.
      - V2: + reverse.
      - V3: + reverse + activity.
      - V4: all.
    - Each variant's weights are fitted on **valid** (listwise softmax cross-entropy). Test is scored once.
    - Paired bootstrap for V3 − V0 (the reciprocal gain) and V4 − V1 (what reciprocity adds beyond the forward
      process). Results are also broken down per witness level.

    **Pre-registered kill test** (run log #127): V3 − V0 ≥ +0.3 MRR with p < 0.01 on at least 3 of 5 datasets.

    **Compute.** CPU only. Measured at the real ICEWS18 size: up to 19 ms per question when no candidate is shared between questions; real candidate lists overlap heavily, which cuts this several-fold. Expect about 1.5-3 h in total.

    No buttons, no time limit, no retries.
    - Test results are uploaded chunk by chunk; a restart continues from the last chunk.
    - The valid pass is deterministic and is recomputed if the session stops before the weights are saved.

    **Results.** `hf://buckets/<bucket>/reciprocal_bayes/`:
    - `results/<dataset>.json`
    - `reports/REPORT.md`
    - `exports/reciprocal_bayes_results.zip`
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
    import scipy, numpy as np
    import marimo as mo
    WORK = os.path.abspath(os.environ.get("RB_WORK", "rb_work"))
    os.makedirs(WORK, exist_ok=True)
    print(f"work folder {WORK}; numpy {np.__version__}, scipy {scipy.__version__}", flush=True)
    return WORK, gc, importlib, json, mo, np, os, resource, sys, time, zipfile


@app.cell
def _(WORK, importlib, os, sys):
    # ---- LIBRARIES (the same files as experiments/witness_process/wp_lib.py and rb_lib.py) ----------------------------------------
    WP_SRC = r'''"""Witness process (WP) screening library: a hierarchical, recency-discounted Pitman-Yor ladder over witness contexts,
fitted by prequential likelihood on TRAINING history only, then (E1) level-share / answerability law, (E2) per-level
MRR and Identity 1 predicted by self-simulation, (E3) Law R slope predicted from the fitted process, (E4) standalone
MRR, and (E5) fusion with the 4-seed closure-learner ensemble (weights chosen on VALID, test scored once).

Ladder (each level backs off to the one below):
  L3 stream (s, r)  decayed counts c3(o) = sum_{past (s,r,o,tau)} (t - tau)^-gamma
  L2 subject s      decayed counts c2(o) = sum_{past (s,*,o,tau)} (t - tau)^-gamma
  L1 two hops       walk counts    c1(o) = (A A)[s, o], A[s,o] = #past events between s and o, o != s
  L0 relation r     continuation   c0(o) = #distinct past subjects with (r, o)
  base              uniform 1/N
  P_k(o) = [max(c_k(o) - d_k, 0) + (theta_k + D_k) P_{k-1}(o)] / (theta_k + C_k),  C_k = sum c_k,  D_k = sum min(c_k, d_k)
Every history statistic of a question at time t uses only events with time < t (the protocol of the closure learner).
No retries anywhere: any failure stops with the full error.
"""
import os, re, io, json, time, tarfile, shutil, pickle, hashlib, math, traceback
import numpy as np
from collections import defaultdict

REGCN_TGZ = "https://github.com/Lee-zix/RE-GCN/raw/master/data-release.tar.gz"
DATASETS = {"ICEWS14": "data/ICEWS14s", "ICEWS18": "data/ICEWS18", "ICEWS05-15": "data/ICEWS05-15",
            "GDELT": "data/GDELT", "YAGO": "data/YAGO", "WIKI": "data/WIKI"}
# 4-seed closure-learner candidate dumps already in the bucket (seed 0 of ICEWS from closure_experts)
DUMPS = {
    "ICEWS14": ["closure_experts/cands/ICEWS14.pkl"] + [f"closure_ensemble/cands/ICEWS14_seed{k}.pkl" for k in (1, 2, 3)],
    "ICEWS18": ["closure_experts/cands/ICEWS18.pkl"] + [f"closure_ensemble/cands/ICEWS18_seed{k}.pkl" for k in (1, 2, 3)],
    "ICEWS05-15": ["closure_experts/cands/ICEWS05-15.pkl"] + [f"closure_ensemble/cands/ICEWS05-15_seed{k}.pkl" for k in (1, 2, 3)],
    "YAGO": [f"closure_ensemble_yw/cands/YAGO_seed{k}.pkl" for k in range(4)],
    "WIKI": [f"closure_ensemble_yw/cands/WIKI_seed{k}.pkl" for k in range(4)],
    "GDELT": [],
}
LEVELS = ("W3", "W2", "W1", "W0", "Wn")
# ladder ablations, each refitted on train: (levels switched on for L0 continuation, L1 two-hop, L2 subject, L3 stream; gamma free?)
VARIANTS = {"no_decay": ((1, 1, 1, 1), False), "no_two_hop": ((1, 0, 1, 1), True), "no_continuation": ((0, 1, 1, 1), True),
            "no_subject": ((1, 1, 0, 1), True), "stream_only": ((0, 0, 0, 1), True)}
GAMMAS = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
DGRID_DEC = np.linspace(0.0, 1.0, 41)       # discount grid for the decayed levels (L3, L2)
DGRID_CNT = np.linspace(0.0, 5.0, 41)       # discount grid for the count levels (L1, L0)
LAMBDAS = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
BONUS = np.array([0.0, 1.0, 2.0, 4.0, 1e3])
# published / reproduced reference numbers (test MRR x100) for the report
REF = {
    "ours_single_4seed": {"ICEWS14": 47.61, "ICEWS18": 35.23, "ICEWS05-15": 53.27, "GDELT": 26.32, "YAGO": 92.09, "WIKI": 83.48},
    "ours_ensemble": {"ICEWS14": 48.01, "ICEWS18": 35.78, "ICEWS05-15": 53.72, "YAGO": 92.19, "WIKI": 83.82},
    "FreqDiff_reproduced": {"ICEWS14": 44.00, "ICEWS18": 33.00, "ICEWS05-15": 48.28, "GDELT": 22.91},
    "Recurrency_published": {"ICEWS18": 28.7, "GDELT": 24.5, "YAGO": 90.9, "WIKI": 81.5},
}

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
    local = os.environ.get("WP_LOCAL_TGZ")          # offline test hook only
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
        t = download(REGCN_TGZ, os.path.join(root, "regcn.tgz"), 10_000_000 if not os.environ.get("WP_LOCAL_TGZ") else 1)
        os.makedirs(raw, exist_ok=True)
        with tarfile.open(t) as f:
            f.extractall(raw, [m for m in f.getmembers() if not os.path.basename(m.name).startswith("._")])
        log("RE-GCN data unpacked")
    for n, d in DATASETS.items():
        for sp in ("train", "valid", "test"):
            p = os.path.join(raw, d, f"{sp}.txt")
            if not os.path.exists(p):
                raise FileNotFoundError(f"{n}: {p} is missing after unpacking the RE-GCN archive")
    return raw


def load_dataset(raw, name):
    """Same loading as the closure learner: integer ids, time stamps remapped to consecutive indices over all splits."""
    d = os.path.join(raw, DATASETS[name])
    enc = {}
    for k in ("train", "valid", "test"):
        with open(os.path.join(d, f"{k}.txt")) as fh:
            enc[k] = np.array([[int(x) for x in l.rstrip("\n").split("\t")[:4]] for l in fh if l.strip()], np.int64)
    allt = np.unique(np.concatenate([v[:, 3] for v in enc.values()]))
    for k in enc:
        enc[k][:, 3] = np.searchsorted(allt, enc[k][:, 3])
    ne = int(max(v[:, [0, 2]].max() for v in enc.values())) + 1
    p = os.path.join(d, "entity2id.txt")
    if os.path.exists(p):
        with open(p) as fh:
            ids = [int(l.rstrip("\n").split("\t")[1]) for l in fh if len(l.rstrip("\n").split("\t")) >= 2]
        ne = max(ne, max(ids) + 1)
    nr = int(max(v[:, 1].max() for v in enc.values())) + 1
    return dict(name=name, splits=enc, NE=ne, NR=nr, NT=len(allt))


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

    def _remote_full(self, full):
        return full

    def put(self, rel):
        src = self.lpath(rel)
        if self.local_dir:
            dst = os.path.join(self.local_dir, self.prefix, *rel.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst + ".tmp"); os.replace(dst + ".tmp", dst)
        else:
            self.api.batch_bucket_files(self.bucket, add=[(src, f"{self.prefix}/{rel}")], token=self.token)

    def listing(self, prefix_full):
        """Paths (bucket-relative, full) under prefix_full -> size."""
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
        """Download a bucket file (full bucket path) to dst."""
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


# ------------------------------------------------------------------------------------------------- history state
class Timeline:
    """All facts with inverses; subject-sorted view for histories, time-sorted view for incremental state."""

    def __init__(self, D):
        NR = D["NR"]
        self.N, self.NR2, self.NT = D["NE"], 2 * NR, D["NT"]
        self.sp = {k: with_inverse(v, NR) for k, v in D["splits"].items()}
        allf = np.vstack([self.sp["train"], self.sp["valid"], self.sp["test"]])
        A = allf[np.lexsort((allf[:, 3], allf[:, 0]))]
        self.A, self.starts = A, np.searchsorted(A[:, 0], np.arange(self.N + 1))
        # pair ids: every (s, o) pair gets a global id; ids of one subject are contiguous and sorted by o
        pk, self.pid = np.unique(A[:, 0] * self.N + A[:, 2], return_inverse=True)
        self.pid = self.pid.ravel()
        self.pair_obj = (pk % self.N).astype(np.int64)
        self.pair_start = np.searchsorted(pk // self.N, np.arange(self.N + 1))
        self._cache_t, self._cache = None, {}
        C = allf[np.argsort(allf[:, 3], kind="stable")]
        self.C, self.tst = C, np.searchsorted(C[:, 3], np.arange(self.NT + 1))
        self.truth = defaultdict(set)
        for s, r, o, t in allf.tolist():
            self.truth[(s, r, t)].add(o)
        # running state: everything with time < self.t_now
        import scipy.sparse as sp
        self._sp = sp
        self.t_now, self.n_in = 0, 0
        self.adj = sp.csr_matrix((self.N, self.N), dtype=np.float64)
        self.cont = np.zeros((self.NR2, self.N), np.int32)
        self.cont_keys = set()
        self.seen = np.zeros(self.N, bool)

    def advance_to(self, t):
        """Bring the state to 'all events with time < t' (t never decreases)."""
        if t < self.t_now:
            raise RuntimeError(f"time went backwards: {t} < {self.t_now}")
        hi = self.tst[t]
        E = self.C[self.n_in:hi]
        if len(E):
            self.adj = (self.adj + self._sp.csr_matrix((np.ones(len(E)), (E[:, 0], E[:, 2])), shape=(self.N, self.N))).tocsr()
            self.seen[E[:, 0]] = True; self.seen[E[:, 2]] = True
            keys = (E[:, 1] * self.N + E[:, 2]) * self.N + E[:, 0]
            for k, r, o in zip(keys.tolist(), E[:, 1].tolist(), E[:, 2].tolist()):
                if k not in self.cont_keys:
                    self.cont_keys.add(k); self.cont[r, o] += 1
        self.n_in, self.t_now = hi, t

    def subject_history(self, s, t):
        h = self.A[self.starts[s]:self.starts[s + 1]]
        return h[:np.searchsorted(h[:, 3], t)]

    def two_hop_rows(self, S):
        """Walk counts (A A)[s, :] for the subjects S at the current time, as a CSR matrix (row i = S[i])."""
        R = (self.adj[S] @ self.adj).tocsr()
        R.sort_indices()
        return R


class SubjectStats:
    """History of one subject before t, shared by every question with that subject at time t."""

    def __init__(self, TL, s, t):
        a, b = TL.starts[s], TL.starts[s + 1]
        k = a + np.searchsorted(TL.A[a:b, 3], t)
        self.base, self.nloc = TL.pair_start[s], TL.pair_start[s + 1] - TL.pair_start[s]
        self.lid = TL.pid[a:k] - self.base
        self.rel = TL.A[a:k, 1]
        self.ages = (t - TL.A[a:k, 3]).astype(np.float64)
        self.logages = np.log(self.ages)
        cnt = np.bincount(self.lid, minlength=self.nloc)
        self.loc2 = np.nonzero(cnt)[0]
        self.u2 = TL.pair_obj[self.base + self.loc2]
        self._w, self._c2, self._r = {}, {}, {}

    def w(self, g):
        if g not in self._w:
            self._w[g] = self.ages ** (-g)
        return self._w[g]

    def c2(self, g):
        if g not in self._c2:
            self._c2[g] = np.bincount(self.lid, self.w(g), self.nloc)[self.loc2]
        return self._c2[g]

    def stream(self, r, TL):
        if r not in self._r:
            m = self.rel == r
            lid = self.lid[m]
            loc3 = np.nonzero(np.bincount(lid, minlength=self.nloc))[0]
            last = np.full(self.nloc, np.inf)
            np.minimum.at(last, lid, self.ages[m])
            self._r[r] = dict(m=m, lid=lid, loc3=loc3, u3=TL.pair_obj[self.base + loc3], last3=last[loc3], c3={})
        return self._r[r]

    def c3(self, r, g, TL):
        st = self.stream(r, TL)
        if g not in st["c3"]:
            st["c3"][g] = np.bincount(st["lid"], self.w(g)[st["m"]], self.nloc)[st["loc3"]]
        return st["c3"][g]


class QueryCtx:
    """Per-question raw statistics at time t (shared by the fit and the full distribution)."""
    __slots__ = ("s", "r", "t", "S", "TL", "u2", "u3", "last3", "h1_idx", "h1_val", "c0_idx", "c0_val")

    @staticmethod
    def build(TL, s, r, t, hop_row):
        if TL._cache_t != t:
            TL._cache_t, TL._cache = t, {}
        if s not in TL._cache:
            TL._cache[s] = SubjectStats(TL, s, t)
        q = QueryCtx(); q.s, q.r, q.t, q.TL = s, r, t, TL
        q.S = TL._cache[s]
        st = q.S.stream(r, TL)
        q.u2, q.u3, q.last3 = q.S.u2, st["u3"], st["last3"]
        idx, val = hop_row.indices, hop_row.data
        keep = idx != s
        q.h1_idx, q.h1_val = idx[keep], val[keep]
        row = TL.cont[r]
        q.c0_idx = np.nonzero(row)[0]; q.c0_val = row[q.c0_idx].astype(np.float64)
        return q

    def decayed(self, gamma, level):
        if level == 3:
            return self.S.c3(self.r, float(gamma), self.TL)
        return self.S.c2(float(gamma))


def _interp(p, idx, c, theta, d):
    if len(c) == 0:
        return p
    C = c.sum(); D = np.minimum(c, d).sum()
    out = p * ((theta + D) / (theta + C))
    out[idx] += np.maximum(c - d, 0.0) / (theta + C)
    return out


def distribution(q, N, P):
    on = P.get("on", (1, 1, 1, 1))
    p = np.full(N, 1.0 / N)
    if on[0]:
        p = _interp(p, q.c0_idx, q.c0_val, P["theta"][0], P["d"][0])
    if on[1]:
        p = _interp(p, q.h1_idx, q.h1_val, P["theta"][1], P["d"][1])
    if on[2]:
        p = _interp(p, q.u2, q.decayed(P["gamma"], 2), P["theta"][2], P["d"][2])
    if on[3]:
        p = _interp(p, q.u3, q.decayed(P["gamma"], 3), P["theta"][3], P["d"][3])
    return p


def levels_vector(q, N, seen):
    lev = np.full(N, 4, np.int8)
    lev[seen] = 3
    lev[q.h1_idx] = 2
    lev[q.u2] = 1
    lev[q.u3] = 0
    return lev


# ------------------------------------------------------------------------------------------------- fitting
def _sum_min(c, grid):
    """D(d) = sum_o min(c_o, d) at every d of the grid, in O(n log n) (sort once, then cumulative sums)."""
    if len(c) == 0:
        return np.zeros(len(grid))
    cs = np.sort(c); cum = np.r_[0.0, np.cumsum(cs)]
    j = np.searchsorted(cs, grid, "left")          # entries below d
    return cum[j] + grid * (len(cs) - j)


def fit_record(q, o):
    """Compact statistics of one (question, answer) pair: enough for the exact likelihood on the parameter grids."""
    rec = {}
    for k in (3, 2):
        u = q.u3 if k == 3 else q.u2
        j = np.searchsorted(u, o)
        has = j < len(u) and u[j] == o
        C, ct, Dg = [], [], []
        for g in GAMMAS:
            c = q.decayed(g, k)
            C.append(c.sum()); ct.append(c[j] if has else 0.0)
            Dg.append(_sum_min(c, DGRID_DEC))
        rec[k] = (np.array(C), np.array(ct), np.array(Dg))
    for k, (idx, val) in ((1, (q.h1_idx, q.h1_val)), (0, (q.c0_idx, q.c0_val))):
        m = idx == o
        ct = float(val[m][0]) if m.any() else 0.0
        Dg = _sum_min(val, DGRID_CNT)
        rec[k] = (float(val.sum()), ct, Dg)
    return rec


class FitSet:
    """Packed fit records. Discount sums are stored transposed per (level, gamma) as (41, n) so that the
    two grid columns needed for linear interpolation are contiguous rows."""

    def __init__(self, recs, N):
        self.N, self.n = N, len(recs)
        self.lv = {}
        for k in range(4):
            C = np.array([r[k][0] for r in recs]); ct = np.array([r[k][1] for r in recs])
            Dg = np.array([r[k][2] for r in recs])
            if k >= 2:   # (n, G), (n, G), (n, G, 41)
                self.lv[k] = [dict(C=np.ascontiguousarray(C[:, gi]), ct=np.ascontiguousarray(ct[:, gi]),
                                   DT=np.ascontiguousarray(Dg[:, gi, :].T), has=C[:, gi] > 0) for gi in range(len(GAMMAS))]
            else:
                one = dict(C=C, ct=ct, DT=np.ascontiguousarray(Dg.T), has=C > 0)
                self.lv[k] = [one] * len(GAMMAS)

    @staticmethod
    def _D(DT, grid, d):
        j = int(np.clip(np.searchsorted(grid, d) - 1, 0, len(grid) - 2)); w = (d - grid[j]) / (grid[j + 1] - grid[j])
        return DT[j] * (1 - w) + DT[j + 1] * w

    def loglik(self, gi, theta, d, on=(1, 1, 1, 1)):
        p = np.full(self.n, 1.0 / self.N)
        for k in (0, 1, 2, 3):
            if not on[k]:
                continue
            L = self.lv[k][gi]
            D = self._D(L["DT"], DGRID_DEC if k >= 2 else DGRID_CNT, d[k])
            new = (np.maximum(L["ct"] - d[k], 0) + (theta[k] + D) * p) / (theta[k] + L["C"])
            p = np.where(L["has"], new, p)
        return np.log(np.maximum(p, 1e-300))


LOG_THETA_MAX = 30.0   # theta up to e^30 lets the optimiser switch a level off even when its counts are huge (walk counts)


def params_to_x(P):
    """Full-model start vector equivalent to a fitted variant: switched-off levels get theta = e^30, d = 0."""
    on = P.get("on", (1, 1, 1, 1))
    lt = [min(max(math.log(P["theta"][k]), -6.0), LOG_THETA_MAX) if on[k] else LOG_THETA_MAX for k in range(4)]
    dd = [P["d"][k] if on[k] else 0.0 for k in range(4)]
    return np.r_[lt, dd]


def fit_params(fs, on=(1, 1, 1, 1), gamma_free=True, extra=()):
    """Grid over gamma; L-BFGS-B over log theta and d from two fixed starts plus any extra (gamma, x) starts.
    Passing every nested variant's solution as an extra start guarantees the full model's train NLL is <= theirs."""
    from scipy.optimize import minimize
    lo = np.r_[np.full(4, -6.0), 0, 0, 0, 0]; hi = np.r_[np.full(4, LOG_THETA_MAX), 5, 5, 1, 1]
    best, table = None, []
    for gi, g in enumerate(GAMMAS):
        if not gamma_free and g != 0.0:
            continue
        f = lambda x: -fs.loglik(gi, np.exp(x[:4]), x[4:], on).mean()
        starts = [np.r_[np.zeros(4), 0.5, 0.5, 0.3, 0.3], np.r_[np.full(4, 2.0), 1.5, 1.5, 0.1, 0.6]]
        starts += [np.clip(x, lo, hi) for (ge, x) in extra if abs(ge - g) < 1e-12]
        r = None
        for x0 in starts:
            ri = minimize(f, x0, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                          options=dict(ftol=1e-13, gtol=1e-9, maxiter=1000))
            if r is None or ri.fun < r.fun:
                r = ri
        table.append(dict(gamma=float(g), nll=float(r.fun)))
        if best is None or r.fun < best[0]:
            best = (float(r.fun), dict(gamma=float(g), theta=np.exp(r.x[:4]).tolist(), d=r.x[4:].tolist(), on=list(on)))
    return best[1], best[0], table


# ------------------------------------------------------------------------------------------------- ensemble dumps
def _combine_z(lists):
    U = np.unique(np.concatenate([c for c, _ in lists]))
    tot = np.zeros(len(U))
    for c, sc in lists:
        pos = np.searchsorted(U, c)
        z = (sc - sc.mean()) / (sc.std() + 1e-9)
        v = np.full(len(U), z.min() - 1.0 if len(z) else 0.0); v[pos] = z
        tot += v
    return U, tot / len(lists)


def _rr_set(U, sc, o):
    j = np.searchsorted(U, o)
    if not (j < len(U) and U[j] == o):
        return 0.0
    so = sc[j]
    return 1.0 / (1 + (sc > so).sum() + ((sc == so).sum() - 1) / 2)


def fused_rr(lp, iu, bz, ok, lam, bon):
    """Reciprocal rank (ties half) of entity ok under score_g = lam_g * lp + [in U] * (bz + bon_g), for every grid
    point g at once. Non-candidates are counted with one sorted array instead of a (G, N) matrix."""
    nonU = np.sort(lp[~iu]); n_non = len(nonU)
    cl, cz = lp[iu], bz[iu]
    Sc = lam[:, None] * cl[None, :] + cz[None, :] + bon[:, None]          # (G, |U|)
    if iu[ok]:
        so = lam * lp[ok] + bz[ok] + bon
        above_c = (Sc > so[:, None]).sum(1); tie_c = (Sc == so[:, None]).sum(1) - 1
        above_n = np.where(lam > 0, n_non - np.searchsorted(nonU, np.where(lam > 0, so / np.where(lam > 0, lam, 1), 0), "right"),
                           np.where(so < 0, n_non, 0))
        tie_n = np.where(lam > 0, 0, np.where(so == 0, n_non, 0))
    else:
        so = lam * lp[ok]
        above_c = (Sc > so[:, None]).sum(1); tie_c = (Sc == so[:, None]).sum(1)
        a = n_non - np.searchsorted(nonU, lp[ok], "right"); e = np.searchsorted(nonU, lp[ok], "right") - np.searchsorted(nonU, lp[ok], "left") - 1
        above_n = np.where(lam > 0, a, 0); tie_n = np.where(lam > 0, e, n_non - 1)
    return 1.0 / (1 + above_c + above_n + (tie_c + tie_n) / 2)


def load_ensemble(store, ds, cache_dir):
    """-> {split: {(s,r,o,t): (U, z)}} from the 4 seeds' dumps, with the alignment checked."""
    paths = DUMPS[ds]
    if not paths:
        return None
    dumps = []
    for p in paths:
        dst = os.path.join(cache_dir, p.replace("/", "__"))
        if not os.path.exists(dst):
            store.get_full(p, dst)
        with open(dst, "rb") as f:
            dumps.append(pickle.load(f))
        log(f"  {ds}: loaded {p}")
    out = {}
    for split in ("valid", "test"):
        Q = [q[:4] for q in dumps[0][f"{split}_cand"]]
        for d in dumps[1:]:
            if [q[:4] for q in d[f"{split}_cand"]] != Q:
                raise ValueError(f"{ds} {split}: the seeds' dumps list different questions or a different order")
        m = {}
        for i, key in enumerate(Q):
            lists = [(d[f"{split}_cand"][i][4], d[f"{split}_cand_score"][i]) for d in dumps]
            U, z = _combine_z(lists)
            m[tuple(int(x) for x in key)] = (U.astype(np.int64), z)
        out[split] = m
    del dumps
    for p in paths:   # the dumps are large; the combined form is all that is needed
        f = os.path.join(cache_dir, p.replace("/", "__"))
        if os.path.exists(f):
            os.remove(f)
    return out


# ------------------------------------------------------------------------------------------------- one dataset
def ols_slope(x, y, min_n=30):
    if len(x) < min_n:
        return float("nan")
    x = np.asarray(x, float); y = np.asarray(y, float)
    return float(np.polyfit(x, y, 1)[0])


def run_dataset(D, store, cfg, cache_dir):
    ds = D["name"]; t_start = time.time()
    TL = Timeline(D); N = TL.N
    log(f"{ds}: {N} entities, {TL.NR2} relations (with inverses), {TL.NT} time steps, "
        f"{len(TL.sp['train'])}/{len(TL.sp['valid'])}/{len(TL.sp['test'])} train/valid/test questions")
    ens = load_ensemble(store, ds, cache_dir) if cfg["fusion"] else None
    if ens is not None:   # preflight: every dumped question must be a question of this dataset
        for split in ("valid", "test"):
            have = set(map(tuple, TL.sp[split].tolist()))
            miss = [k for k in ens[split] if k not in have]
            if miss:
                raise ValueError(f"{ds} {split}: {len(miss)} dumped questions are not in the data, e.g. {miss[:3]}")
            if len(ens[split]) != len(have):
                raise ValueError(f"{ds} {split}: {len(ens[split])} dumped questions vs {len(have)} in the data")
        log(f"  {ds}: ensemble dumps aligned with the data")
    # ---------------- fit on training history only (prequential)
    prel = f"state/{ds}_params.json"
    tr_times = np.unique(TL.sp["train"][:, 3])
    fit_times = tr_times[len(tr_times) // 2:]
    fit_times = fit_times[np.linspace(0, len(fit_times) - 1, min(cfg["fit_times"], len(fit_times))).round().astype(int)]
    fit_times = np.unique(fit_times)
    if store.exists(prel):
        store.pull(prel); _js = json.load(open(store.lpath(prel))); P, PV = _js["params"], _js["variants"]
        log(f"  {ds}: fitted parameters loaded from the bucket: {P}")
    else:
        t0 = time.time(); rng = np.random.default_rng(cfg["seed"]); recs = []
        per_t = int(math.ceil(cfg["fit_queries"] / len(fit_times)))
        trq = TL.sp["train"]
        for t in fit_times:
            TL.advance_to(int(t))
            Q = trq[trq[:, 3] == t]
            if len(Q) > per_t:
                Q = Q[rng.choice(len(Q), per_t, replace=False)]
            S, inv = np.unique(Q[:, 0], return_inverse=True)
            R = TL.two_hop_rows(S)
            for i, (s, r, o, _) in enumerate(Q.tolist()):
                recs.append(fit_record(QueryCtx.build(TL, s, r, int(t), R[inv[i]]), o))
        fs = FitSet(recs, N)
        PV, NLLV = {}, {}
        for _v, (_on, _gf) in VARIANTS.items():
            PV[_v], NLLV[_v], _ = fit_params(fs, _on, _gf)
        P, nll, table = fit_params(fs, extra=[(PV[_v]["gamma"], params_to_x(PV[_v])) for _v in PV])
        # theta -> infinity (a level switched off) is a limit inside the full family that a finite theta only
        # approaches; so the full model is the best of its own fit and the nested fits (exact switch-off).
        P["selected_from"] = "full"
        for _v in PV:
            if NLLV[_v] < nll:
                nll, P = NLLV[_v], dict(PV[_v], selected_from=_v)
        log(f"  {ds}: ablation fits (train nll): full {nll:.4f}, " + ", ".join(f"{k} {v:.4f}" for k, v in NLLV.items()))
        store.save_json(prel, dict(params=P, nll=nll, gamma_table=table, n_fit=len(recs), variants=PV, variants_nll=NLLV,
                                   fit_times=[int(x) for x in fit_times], seconds=time.time() - t0))
        log(f"  {ds}: fitted on {len(recs)} training questions in {time.time() - t0:.0f}s: gamma {P['gamma']}, "
            f"theta {np.round(P['theta'], 3).tolist()}, d {np.round(P['d'], 3).tolist()}, nll {nll:.4f}, selected: {P['selected_from']}")
        del recs, fs
    # ---------------- evaluation pass over valid (only if fusion) and test, checkpointed per chunk of time steps
    splits = (["valid"] if ens is not None else []) + ["test"]
    lam, bon = np.meshgrid(LAMBDAS, BONUS, indexing="ij"); lam, bon = lam.ravel(), bon.ravel()
    K = cfg["n_sim"]
    for split in splits:
        Qall = TL.sp[split]; Qall = Qall[np.argsort(Qall[:, 3], kind="stable")]
        times = np.unique(Qall[:, 3])
        chunks = np.array_split(times, max(1, int(math.ceil(len(times) / cfg["chunk_times"]))))
        for ci, ch in enumerate(chunks):
            rel = f"arrays/{ds}_{split}_chunk{ci:03d}.npz"
            if store.exists(rel):
                continue
            t0 = time.time()
            Qc = Qall[np.isin(Qall[:, 3], ch)]
            n = len(Qc)
            out = dict(q=Qc, rr=np.zeros(n), logp=np.zeros(n), lev=np.zeros(n, np.int8), age=np.full(n, -1.0),
                       share=np.zeros((n, 5)), sim_lev=np.zeros((n, K), np.int8), sim_rr=np.zeros((n, K)),
                       sim_age=np.full((n, K), -1.0), **{f"rr_{v}": np.zeros(n) for v in VARIANTS})
            if ens is not None:
                out["rr_ens"] = np.zeros(n); out["rr_fuse"] = np.zeros((n, len(lam)), np.float32)
            row = 0
            for t in ch:
                TL.advance_to(int(t))
                Q = Qc[Qc[:, 3] == t]
                rng = np.random.default_rng([cfg["seed"], int(t), 1 if split == "test" else 0])
                S, inv = np.unique(Q[:, 0], return_inverse=True)
                R = TL.two_hop_rows(S)
                for i, (s, r, o, _) in enumerate(Q.tolist()):
                    q = QueryCtx.build(TL, s, r, int(t), R[inv[i]])
                    p = distribution(q, N, P)
                    lev = levels_vector(q, N, TL.seen)
                    filt = TL.truth[(s, r, int(t))] - {o}
                    keep = np.ones(N, bool)
                    if filt:
                        keep[list(filt)] = False
                    pk = p[keep]; ok = int(keep[:o].sum())
                    out["rr"][row] = 1.0 / (1 + (pk > pk[ok]).sum() + ((pk == pk[ok]).sum() - 1) / 2)
                    for _v in VARIANTS:
                        _pv = distribution(q, N, PV[_v])[keep]
                        out[f"rr_{_v}"][row] = 1.0 / (1 + (_pv > _pv[ok]).sum() + ((_pv == _pv[ok]).sum() - 1) / 2)
                    out["logp"][row] = math.log(p[o]); out["lev"][row] = lev[o]
                    j3 = np.searchsorted(q.u3, o)
                    if j3 < len(q.u3) and q.u3[j3] == o:
                        out["age"][row] = q.last3[j3]
                    out["share"][row] = np.bincount(lev, p, 5)
                    # self-simulation: the fitted process as the world (no answer used)
                    srt = np.sort(p)
                    smp = rng.choice(N, K, p=p / p.sum())
                    ps = p[smp]
                    gt = N - np.searchsorted(srt, ps, "right"); eq = np.searchsorted(srt, ps, "right") - np.searchsorted(srt, ps, "left")
                    out["sim_rr"][row] = 1.0 / (1 + gt + (eq - 1) / 2); out["sim_lev"][row] = lev[smp]
                    j = np.searchsorted(q.u3, smp); j = np.minimum(j, max(len(q.u3) - 1, 0))
                    if len(q.u3):
                        hit = q.u3[j] == smp
                        out["sim_age"][row] = np.where(hit, q.last3[j], -1.0)
                    if ens is not None:
                        U, z = ens[split][(s, r, o, int(t))]
                        out["rr_ens"][row] = _rr_set(U, z, o)
                        bonus = np.zeros(N); isU = np.zeros(N, bool); isU[U] = True; bonus[U] = z
                        out["rr_fuse"][row] = fused_rr(np.log(p)[keep], isU[keep], bonus[keep], ok, lam, bon)
                    row += 1
            store.save_npz(rel, **out)
            log(f"  {ds} {split}: chunk {ci + 1}/{len(chunks)} ({n} questions, {time.time() - t0:.0f}s, "
                f"chunk MRR {100 * out['rr'].mean():.2f})")
    res = analyse(ds, store, splits, len(chunks_of(TL, splits, cfg)), cfg, P)
    res["seconds_total_this_session"] = time.time() - t_start
    store.save_json(f"results/{ds}.json", res)
    return res


def chunks_of(TL, splits, cfg):
    return {s: int(math.ceil(len(np.unique(TL.sp[s][:, 3])) / cfg["chunk_times"])) for s in splits}


def _load_split(store, ds, split, nchunks):
    parts = []
    for ci in range(nchunks):
        rel = f"arrays/{ds}_{split}_chunk{ci:03d}.npz"
        if not os.path.exists(store.lpath(rel)):
            store.pull(rel)
        parts.append(dict(np.load(store.lpath(rel))))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def analyse(ds, store, splits, _unused, cfg, P):
    TLn = None
    res = dict(dataset=ds, params=P, kill_criteria={})
    nch = {}
    for split in splits:
        n = 0
        while os.path.exists(store.lpath(f"arrays/{ds}_{split}_chunk{n:03d}.npz")) or store.exists(f"arrays/{ds}_{split}_chunk{n:03d}.npz"):
            n += 1
        nch[split] = n
    A = {s: _load_split(store, ds, s, nch[s]) for s in splits}
    T = A["test"]
    lev = T["lev"].astype(int)
    # E1 answerability law: predicted level shares (from the fitted process, no answer used) vs actual
    pred = T["share"].mean(0); act = np.bincount(lev, minlength=5) / len(lev)
    res["E1_level_share"] = {LEVELS[k]: dict(predicted=float(pred[k]), actual=float(act[k])) for k in range(5)}
    qb = np.quantile(T["share"][:, 0], np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(qb, T["share"][:, 0], "right") - 1, 0, 9)
    xs = np.array([T["share"][b == i, 0].mean() for i in range(10) if (b == i).any()])
    ys = np.array([(lev[b == i] == 0).mean() for i in range(10) if (b == i).any()])
    res["E1_reliability_W3"] = dict(bins_pred=xs.tolist(), bins_actual=ys.tolist(),
                                    slope=ols_slope(xs, ys, min_n=3))
    # E2 per-level MRR: self-simulated (predicted) vs actual WP; Identity 1
    sim_l, sim_r = T["sim_lev"].ravel().astype(int), T["sim_rr"].ravel()
    res["E2_level_MRR"] = {LEVELS[k]: dict(predicted=float(sim_r[sim_l == k].mean()) if (sim_l == k).any() else None,
                                           actual=float(T["rr"][lev == k].mean()) if (lev == k).any() else None,
                                           n=int((lev == k).sum())) for k in range(5)}
    res["E2_MRR_predicted_selfsim"] = float(sim_r.mean())
    res["E4_WP_test_MRR"] = float(T["rr"].mean())
    res["test_mean_logp"] = float(T["logp"].mean())
    res["E6_ablation_test_MRR"] = {"full": float(T["rr"].mean()), **{v: float(T[f"rr_{v}"].mean()) for v in VARIANTS}}
    res["E6_ablation_per_level"] = {v: {LEVELS[k]: float(T["rr" if v == "full" else f"rr_{v}"][lev == k].mean())
                                        for k in range(5) if (lev == k).any()} for v in ["full", *VARIANTS]}
    # E3 Law R: RR vs log2(age of the last (s,r,o) witness) on W3 answers
    m = (lev == 0) & (T["age"] >= 1)
    res["E3_lawR_beta_actual_WP"] = -100 * ols_slope(np.log2(T["age"][m]), T["rr"][m])
    sa = T["sim_age"].ravel(); ms = (sim_l == 0) & (sa >= 1)
    res["E3_lawR_beta_predicted"] = -100 * ols_slope(np.log2(sa[ms]), sim_r[ms])
    if "rr_ens" in T:
        res["E3_lawR_beta_actual_ensemble"] = -100 * ols_slope(np.log2(T["age"][m]), T["rr_ens"][m])
        V = A["valid"]
        vgrid = V["rr_fuse"].mean(0); gi = int(np.argmax(vgrid))
        lam, bon = np.meshgrid(LAMBDAS, BONUS, indexing="ij")
        fused = T["rr_fuse"][:, gi].astype(np.float64)
        d = fused - T["rr_ens"]
        rng = np.random.default_rng(0); bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        res["E5_fusion"] = dict(chosen_on_valid=dict(lam=float(lam.ravel()[gi]), bonus=float(bon.ravel()[gi])),
                                valid_ens=float(V["rr_ens"].mean()), valid_fused=float(vgrid[gi]),
                                test_ens=float(T["rr_ens"].mean()), test_fused=float(fused.mean()),
                                delta=float(d.mean()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                p_one_sided=float((bs <= 0).mean()),
                                per_level_delta={LEVELS[k]: float(d[lev == k].mean()) if (lev == k).any() else None for k in range(5)},
                                note="test MRR of the ensemble in this harness has no newcomer layer (z-combination only)")
    # kill criteria (pre-registered, run log #124)
    w3e = abs(pred[0] - act[0])
    res["kill_criteria"]["K1_W3_share_err_pts"] = 100 * float(w3e)
    res["kill_criteria"]["K1_pass_this_dataset"] = bool(100 * w3e <= 3 and 0.8 <= res["E1_reliability_W3"]["slope"] <= 1.2)
    res["kill_criteria"]["K2b_selfsim_err_pts"] = 100 * float(res["E2_MRR_predicted_selfsim"] - res["E4_WP_test_MRR"])
    res["kill_criteria"]["K_R_beta_err"] = float(res["E3_lawR_beta_predicted"] - res["E3_lawR_beta_actual_WP"])
    if "E5_fusion" in res:
        f = res["E5_fusion"]
        res["kill_criteria"]["K3_pass_this_dataset"] = bool(100 * f["delta"] >= 0.3 and f["p_one_sided"] < 0.01)
    fd = REF["FreqDiff_reproduced"].get(ds)
    if fd is not None:
        res["kill_criteria"]["K2_beats_reproduced_FreqDiff"] = bool(100 * res["E4_WP_test_MRR"] >= fd)
    return res


def report(results):
    L = ["# Witness process screening (test MRR x100; every parameter fitted on training history, fusion weights on valid)\n"]
    L.append("| dataset | WP alone | ours single | ensemble (harness) | ensemble + WP | delta [95% CI] | p | Recurrency pub. | FreqDiff repr. |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for ds, r in results.items():
        f = r.get("E5_fusion")
        L.append(f"| {ds} | {100 * r['E4_WP_test_MRR']:.2f} | {REF['ours_single_4seed'].get(ds, '-')} | "
                 + (f"{100 * f['test_ens']:.2f} | {100 * f['test_fused']:.2f} | {100 * f['delta']:+.2f} [{100 * f['ci95'][0]:+.2f}, {100 * f['ci95'][1]:+.2f}] | {f['p_one_sided']:.4f}" if f else "- | - | - | -")
                 + f" | {REF['Recurrency_published'].get(ds, '-')} | {REF['FreqDiff_reproduced'].get(ds, '-')} |")
    L.append("\n## E1 answerability law: share of test questions per witness level, predicted from training history vs actual\n")
    L.append("| dataset | " + " | ".join(f"{k} pred/act" for k in LEVELS) + " | W3 reliability slope |")
    L.append("|---|" + "---|" * 6)
    for ds, r in results.items():
        e = r["E1_level_share"]
        L.append(f"| {ds} | " + " | ".join(f"{100 * e[k]['predicted']:.1f}/{100 * e[k]['actual']:.1f}" for k in LEVELS)
                 + f" | {r['E1_reliability_W3']['slope']:.2f} |")
    L.append("\n## E2 per-level MRR predicted by self-simulation vs actual (WP alone)\n")
    L.append("| dataset | " + " | ".join(f"{k} pred/act" for k in LEVELS) + " | MRR pred/act |")
    L.append("|---|" + "---|" * 6)
    for ds, r in results.items():
        e = r["E2_level_MRR"]
        cell = lambda k: "-" if e[k]["actual"] is None else f"{100 * (e[k]['predicted'] or 0):.1f}/{100 * e[k]['actual']:.1f}"
        L.append(f"| {ds} | " + " | ".join(cell(k) for k in LEVELS)
                 + f" | {100 * r['E2_MRR_predicted_selfsim']:.2f}/{100 * r['E4_WP_test_MRR']:.2f} |")
    L.append("\n## E3 Law R: points of RR lost per doubling of witness age (W3 answers)\n")
    L.append("| dataset | gamma | predicted by the process | actual, WP | actual, ensemble |")
    L.append("|---|---|---|---|---|")
    for ds, r in results.items():
        L.append(f"| {ds} | {r['params']['gamma']} | {r['E3_lawR_beta_predicted']:.2f} | {r['E3_lawR_beta_actual_WP']:.2f} | "
                 f"{r.get('E3_lawR_beta_actual_ensemble', float('nan')):.2f} |")
    L.append("\n## E6 ladder ablation (each variant refitted on train; test MRR of the process alone)\n")
    L.append("| dataset | full | " + " | ".join(VARIANTS) + " |")
    L.append("|---|---|" + "---|" * len(VARIANTS))
    for ds, r in results.items():
        e = r["E6_ablation_test_MRR"]
        L.append(f"| {ds} | {100 * e['full']:.2f} | " + " | ".join(f"{100 * e[v]:.2f}" for v in VARIANTS) + " |")
    L.append("\n## Pre-registered kill criteria\n")
    k1 = sum(r["kill_criteria"]["K1_pass_this_dataset"] for r in results.values())
    k2 = sum(r["kill_criteria"].get("K2_beats_reproduced_FreqDiff", False) for r in results.values() if r["dataset"].startswith("ICEWS"))
    k3 = sum(r["kill_criteria"].get("K3_pass_this_dataset", False) for r in results.values())
    L.append(f"- K1 (W3 share within 3 pts and reliability slope 0.8-1.2): {k1}/{len(results)} datasets (needs 5/6)")
    L.append(f"- K2 (WP alone >= reproduced FreqDiff): {k2}/3 ICEWS datasets (needs 2/3)")
    L.append(f"- K3 (ensemble + WP >= +0.3 with p < 0.01): {k3}/{sum('E5_fusion' in r for r in results.values())} datasets (needs 3/5)")
    for ds, r in results.items():
        L.append(f"- {ds}: " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r["kill_criteria"].items()))
    return "\n".join(L) + "\n"
'''
    RB_SRC = r'''"""Reciprocal Bayes forecasting (RB): a second, exact route to the forward posterior.

For an event (s, r, o, t):  P(o | s, r) = P(s | o, r^-1) * P(o in the r^-1 subject role) / P(s in the r subject role).
The last factor does not depend on o, so ranking candidates o by the forward posterior is the same as ranking them by
  log P(s | o, r^-1)  +  log P(o active in role r^-1).
The two routes use different histories (s's for the forward route, o's for the reverse route), so their errors are
partly independent and a weighted combination reduces the error of either alone.

Here: forward route = the 4-seed closure-learner ensemble (z-scores) and the forward witness process (WP); reverse
route = the witness process evaluated at the reverse question (o, r^-1, ?, t) for the single target s; activity =
decayed counts of o in the r^-1 subject role and overall. Variants (each fitted on VALID by listwise softmax
cross-entropy over the ensemble's candidates, test scored once):
  V0 ensemble | V1 + forward WP | V2 + reverse WP | V3 + reverse WP + activity | V4 all
V3 vs V0 is the reciprocal gain; V4 vs V1 is what reciprocity adds beyond the forward process.
Uses the WP parameters already fitted on train (bucket witness_process/state); the reverse route uses the
no-two-hop variant (its train likelihood is within 0.1% of the full model on every dataset).
"""
import os, json, time, math
import numpy as np
import wp_lib as W

FEATS = ("z", "fwd", "rev", "act_rel", "act_all")
VARIANTS_RB = {"V0_ensemble": ("z",), "V1_fwd": ("z", "fwd"), "V2_rev": ("z", "rev"),
               "V3_rev_act": ("z", "rev", "act_rel", "act_all"), "V4_all": FEATS}


def stats_of(TL, e, t):
    if TL._cache_t != t:
        TL._cache_t, TL._cache = t, {}
    S = TL._cache.get(e)
    if S is None:
        S = TL._cache[e] = W.SubjectStats(TL, e, t)
    return S


class Reverse:
    """log P_WP(s | o, r^-1, t) for many contexts o and one target s, plus o's activity, without building any
    full distribution: each level needs only the count at s and the totals (C, D) of the context."""

    def __init__(self, TL, P):
        if P["on"][1]:
            raise ValueError("the reverse route needs a parameter set without the two-hop level")
        self.TL, self.P, self.N = TL, P, TL.N
        self.g = float(P["gamma"]); self.th = P["theta"]; self.d = P["d"]; self.on = P["on"]
        self.t = None

    def _reset(self, t):
        if self.t != t:
            self.t, self.rel, self.o2, self.o3 = t, {}, {}, {}

    def scores(self, s, rinv, t, O):
        self._reset(t)
        TL, th, d, on, g = self.TL, self.th, self.d, self.on, self.g
        p0 = 1.0 / self.N
        if on[0]:
            if rinv not in self.rel:
                row = TL.cont[rinv].astype(np.float64)
                self.rel[rinv] = (row.sum(), np.minimum(row, d[0]).sum())
            C0, D0 = self.rel[rinv]
            if C0 > 0:
                p0 = (max(TL.cont[rinv, s] - d[0], 0.0) + (th[0] + D0) * p0) / (th[0] + C0)
        b = np.empty(len(O)); a3 = np.empty(len(O)); a2 = np.empty(len(O))
        o2, o3, ss = self.o2, self.o3, np.searchsorted
        for i, o in enumerate(O.tolist()):
            e2 = o2.get(o)
            if e2 is None:
                S = stats_of(TL, o, t)
                c2 = S.c2(g)
                e2 = o2[o] = (c2.sum(), np.minimum(c2, d[2]).sum(), S.u2, c2, S)
            C2, D2, u2, c2, S = e2
            e3 = o3.get((o, rinv))
            if e3 is None:
                c3 = S.c3(rinv, g, TL)
                e3 = o3[(o, rinv)] = (c3.sum(), np.minimum(c3, d[3]).sum(), S.stream(rinv, TL)["u3"], c3)
            C3, D3, u3, c3 = e3
            p = p0
            if on[2] and C2 > 0:
                j = ss(u2, s)
                cs = c2[j] if j < len(u2) and u2[j] == s else 0.0
                p = (max(cs - d[2], 0.0) + (th[2] + D2) * p) / (th[2] + C2)
            if on[3] and C3 > 0:
                j = ss(u3, s)
                cs = c3[j] if j < len(u3) and u3[j] == s else 0.0
                p = (max(cs - d[3], 0.0) + (th[3] + D3) * p) / (th[3] + C3)
            b[i] = math.log(p); a3[i] = math.log(C3 + 1e-3); a2[i] = math.log(C2 + 1e-3)
        return b, a3, a2


def question_features(TL, Pf, rev, ens_entry, s, r, o, t, hop_row):
    """Candidate matrix (n_cand, 5) for one question, the answer's index in it (-1 if not a candidate), its level."""
    U, z = ens_entry
    q = W.QueryCtx.build(TL, s, r, t, hop_row)
    p = W.distribution(q, TL.N, Pf)
    lev = W.levels_vector(q, TL.N, TL.seen)
    rinv = r + TL.NR2 // 2 if r < TL.NR2 // 2 else r - TL.NR2 // 2
    b, a3, a2 = rev.scores(s, rinv, t, U)
    X = np.stack([z, np.log(p[U]), b, a3, a2], 1).astype(np.float32)
    j = np.searchsorted(U, o)
    ans = int(j) if j < len(U) and U[j] == o else -1
    return X, ans, int(lev[o])


# ------------------------------------------------------------------------------------------------- fitting
def _pack(Xs, ans):
    keep = [i for i, a in enumerate(ans) if a >= 0]
    lens = np.array([len(Xs[i]) for i in keep]); starts = np.r_[0, np.cumsum(lens)[:-1]]
    X = np.concatenate([Xs[i] for i in keep]).astype(np.float64)
    tgt = starts + np.array([ans[i] for i in keep])
    return X, starts, lens, tgt


def fit_weights(X, starts, lens, tgt, cols, l2=1e-4):
    """Listwise softmax cross-entropy over each question's candidates (answer present), linear in the features."""
    from scipy.optimize import minimize
    Xc = X[:, cols]
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-9
    Xs = (Xc - mu) / sd
    seg = np.repeat(np.arange(len(starts)), lens)

    def f(w):
        sc = Xs @ w
        m = np.maximum.reduceat(sc, starts)
        e = np.exp(sc - m[seg])
        Z = np.add.reduceat(e, starts)
        nll = -(sc[tgt] - m - np.log(Z)).mean() + l2 * (w @ w)
        pr = e / Z[seg]
        g = (np.add.reduceat(pr[:, None] * Xs, starts) - Xs[tgt]).mean(0) + 2 * l2 * w
        return nll, g

    w0 = np.zeros(len(cols)); w0[0] = 1.0
    r = minimize(f, w0, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    return dict(w=(r.x / sd).tolist(), b=float(-(r.x / sd) @ mu), nll=float(r.fun), cols=list(cols))


def rr_in_set(sc, a):
    if a < 0:
        return 0.0
    so = sc[a]
    return 1.0 / (1 + (sc > so).sum() + ((sc == so).sum() - 1) / 2)


# ------------------------------------------------------------------------------------------------- one dataset
def run_dataset(D, store, cfg, cache_dir):
    ds = D["name"]; t_start = time.time()
    pj = f"state/{ds}_params.json"
    full = f"witness_process/{pj}"
    dst = os.path.join(cache_dir, f"wp_{ds}_params.json")
    store.get_full(full, dst)
    js = json.load(open(dst))
    Pf, Pr = js["params"], js["variants"]["no_two_hop"]
    log_ = W.log
    log_(f"{ds}: forward WP selected={Pf.get('selected_from')} gamma {Pf['gamma']}; reverse WP (no two-hop) gamma {Pr['gamma']}")
    TL = W.Timeline(D)
    ens = W.load_ensemble(store, ds, cache_dir)
    for split in ("valid", "test"):
        have = set(map(tuple, TL.sp[split].tolist()))
        if set(ens[split]) != have:
            raise ValueError(f"{ds} {split}: ensemble dumps and data list different questions")
    log_(f"  {ds}: ensemble dumps aligned with the data")
    rev = Reverse(TL, Pr)
    cols_of = {v: [FEATS.index(c) for c in cs] for v, cs in VARIANTS_RB.items()}
    # ---------------- valid: features in memory (deterministic; recomputed if the session stops), weights fitted
    wrel = f"state/{ds}_rb_weights.json"
    if store.exists(wrel):
        store.pull(wrel); Wt = json.load(open(store.lpath(wrel)))
        log_(f"  {ds}: weights read from the bucket")
    else:
        t0 = time.time()
        Xs, ans = _pass(TL, Pf, rev, ens["valid"], TL.sp["valid"], None, None)
        X, starts, lens, tgt = _pack(Xs, ans)
        Wt = {v: fit_weights(X, starts, lens, tgt, c) for v, c in cols_of.items()}
        vm = {}
        for v, wv in Wt.items():
            vm[v] = float(np.mean([rr_in_set(Xs[i][:, wv["cols"]] @ np.array(wv["w"]), a) for i, a in enumerate(ans)]))
        Wt["_valid_MRR"] = vm; Wt["_seconds"] = time.time() - t0; Wt["_n_valid"] = len(ans)
        store.save_json(wrel, Wt)
        log_(f"  {ds}: weights fitted on valid in {time.time() - t0:.0f}s; valid MRR " +
             ", ".join(f"{k} {100 * v:.2f}" for k, v in vm.items()))
        del Xs, X
    # ---------------- test: per-chunk results, exact resume
    Q = TL.sp["test"]; Q = Q[np.argsort(Q[:, 3], kind="stable")]
    times = np.unique(Q[:, 3]); chunks = np.array_split(times, max(1, int(math.ceil(len(times) / cfg["chunk_times"]))))
    for ci, ch in enumerate(chunks):
        rel = f"arrays/{ds}_test_chunk{ci:03d}.npz"
        if store.exists(rel):
            continue
        t0 = time.time()
        Qc = Q[np.isin(Q[:, 3], ch)]
        Xs, ans, levs = _pass(TL, Pf, rev, ens["test"], Qc, None, None, want_level=True)
        out = dict(q=Qc, lev=np.array(levs, np.int8), ans_in_set=np.array([a >= 0 for a in ans]))
        for v in VARIANTS_RB:
            wv = Wt[v]
            out[f"rr_{v}"] = np.array([rr_in_set(Xs[i][:, wv["cols"]] @ np.array(wv["w"]), a) for i, a in enumerate(ans)])
        store.save_npz(rel, **out)
        log_(f"  {ds} test: chunk {ci + 1}/{len(chunks)} ({len(Qc)} questions, {time.time() - t0:.0f}s, "
             f"V0 {100 * out['rr_V0_ensemble'].mean():.2f} V3 {100 * out['rr_V3_rev_act'].mean():.2f} V4 {100 * out['rr_V4_all'].mean():.2f})")
    res = analyse(ds, store, len(chunks), Wt)
    res["seconds_this_session"] = time.time() - t_start
    store.save_json(f"results/{ds}.json", res)
    return res


def _pass(TL, Pf, rev, ens_split, Q, _a, _b, want_level=False):
    Q = Q[np.argsort(Q[:, 3], kind="stable")]
    Xs, ans, levs = [], [], []
    for t in np.unique(Q[:, 3]):
        TL.advance_to(int(t))
        Qt = Q[Q[:, 3] == t]
        S, inv = np.unique(Qt[:, 0], return_inverse=True)
        R = TL.two_hop_rows(S)
        for i, (s, r, o, _) in enumerate(Qt.tolist()):
            X, a, lv = question_features(TL, Pf, rev, ens_split[(s, r, o, int(t))], s, r, o, int(t), R[inv[i]])
            Xs.append(X); ans.append(a); levs.append(lv)
    return (Xs, ans, levs) if want_level else (Xs, ans)


def analyse(ds, store, nchunks, Wt):
    parts = []
    for ci in range(nchunks):
        rel = f"arrays/{ds}_test_chunk{ci:03d}.npz"
        if not os.path.exists(store.lpath(rel)):
            store.pull(rel)
        parts.append(dict(np.load(store.lpath(rel))))
    T = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    lev = T["lev"].astype(int)
    res = dict(dataset=ds, weights={k: v for k, v in Wt.items()}, test_MRR={}, vs={}, per_level={})
    for v in VARIANTS_RB:
        res["test_MRR"][v] = float(T[f"rr_{v}"].mean())
    rng = np.random.default_rng(0)
    for a, b in (("V3_rev_act", "V0_ensemble"), ("V4_all", "V0_ensemble"), ("V4_all", "V1_fwd"), ("V2_rev", "V0_ensemble")):
        dlt = T[f"rr_{a}"] - T[f"rr_{b}"]
        bs = np.array([dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(2000)])
        res["vs"][f"{a} - {b}"] = dict(delta=float(dlt.mean()), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                       p_one_sided=float((bs <= 0).mean()))
    for k in range(5):
        m = lev == k
        if m.any():
            res["per_level"][W.LEVELS[k]] = dict(n=int(m.sum()), **{v: float(T[f"rr_{v}"][m].mean()) for v in VARIANTS_RB})
    d = res["vs"]["V3_rev_act - V0_ensemble"]
    res["kill_K_RB_pass_this_dataset"] = bool(100 * d["delta"] >= 0.3 and d["p_one_sided"] < 0.01)
    return res


def report(results):
    L = ["# Reciprocal Bayes forecasting (test MRR x100; weights fitted on valid, test scored once)\n",
         "| dataset | V0 ensemble | V1 +fwd WP | V2 +reverse | V3 +reverse+activity | V4 all | V3-V0 [95% CI] | p | V4-V1 | p |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for ds, r in results.items():
        m, a, b = r["test_MRR"], r["vs"]["V3_rev_act - V0_ensemble"], r["vs"]["V4_all - V1_fwd"]
        L.append(f"| {ds} | " + " | ".join(f"{100 * m[v]:.2f}" for v in VARIANTS_RB)
                 + f" | {100 * a['delta']:+.2f} [{100 * a['ci95'][0]:+.2f}, {100 * a['ci95'][1]:+.2f}] | {a['p_one_sided']:.4f}"
                 + f" | {100 * b['delta']:+.2f} | {b['p_one_sided']:.4f} |")
    L.append("\n## Per witness level (test MRR x100): V0 -> V3\n")
    L.append("| dataset | " + " | ".join(W.LEVELS) + " |")
    L.append("|---|" + "---|" * 5)
    for ds, r in results.items():
        pl = r["per_level"]
        L.append(f"| {ds} | " + " | ".join(f"{100 * pl[k]['V0_ensemble']:.1f} -> {100 * pl[k]['V3_rev_act']:.1f}" if k in pl else "-" for k in W.LEVELS) + " |")
    L.append("\n## Fitted weights of V4 (per unit of each feature) and valid MRR\n")
    for ds, r in results.items():
        w = r["weights"]["V4_all"]
        L.append(f"- {ds}: " + ", ".join(f"{FEATS[c]} {wv:+.3f}" for c, wv in zip(w["cols"], w["w"]))
                 + "; valid MRR " + ", ".join(f"{k} {100 * v:.2f}" for k, v in r["weights"]["_valid_MRR"].items()))
    n = sum(r["kill_K_RB_pass_this_dataset"] for r in results.values())
    L.append(f"\n**Pre-registered kill test (run log #127): V3 - V0 >= +0.3 MRR with p < 0.01 on >= 3 of {len(results)} datasets: {n} passed.**\n")
    return "\n".join(L) + "\n"
'''
    _dir = os.path.join(WORK, "code")
    os.makedirs(_dir, exist_ok=True)
    for _name, _src in (("wp_lib", WP_SRC), ("rb_lib", RB_SRC)):
        with open(os.path.join(_dir, _name + ".py"), "w") as _f:
            _f.write(_src)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    for _name in ("rb_lib", "wp_lib"):
        sys.modules.pop(_name, None)
    wp = importlib.import_module("wp_lib")
    rb = importlib.import_module("rb_lib")
    print(f"libraries loaded: wp_lib {len(WP_SRC.splitlines())} lines, rb_lib {len(RB_SRC.splitlines())} lines", flush=True)
    return rb, wp


@app.cell
def _(WORK, os, wp):
    # ---- BUCKET: set HF_BUCKET and HF_TOKEN, or the *_LOCAL_BUCKET folder below. ---------------
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _local = os.environ.get("RB_LOCAL_BUCKET")   # a folder to use instead of a bucket
    STORE = wp.Store(WORK, os.environ["HF_BUCKET"], os.environ["HF_TOKEN"], "reciprocal_bayes",
                     local_dir=os.path.abspath(_local) if _local else None)
    wp.set_logfile(STORE.lpath("logs/run.log"))
    STORE.probe()
    wp.log(f"bucket {'(local test folder)' if _local else os.environ['HF_BUCKET']}/reciprocal_bayes: write, list and delete OK")
    return (STORE,)


@app.cell
def _(STORE, WORK, json, os, wp):
    # ---- DATA AND PREFLIGHT ------------------------------------------------------------------------------------------
    CFG = dict(chunk_times=3)
    DATASETS = [d for d in os.environ.get("RB_DATASETS", "ICEWS14,YAGO,ICEWS05-15,WIKI,ICEWS18").split(",") if d]
    RAW = wp.fetch_data(os.path.join(WORK, "data"))
    _min = int(os.environ.get("RB_MIN_DUMP_BYTES", 10_000_000))
    _have = {}
    for _folder in sorted({_p.rsplit("/", 1)[0] for _d in DATASETS for _p in wp.DUMPS[_d]} | {"witness_process/state"}):
        _have.update(STORE.listing(_folder))
    for _ds in DATASETS:
        if not wp.DUMPS.get(_ds):
            raise ValueError(f"{_ds}: no ensemble candidate dumps exist for this dataset")
        for _p in wp.DUMPS[_ds]:
            if _have.get(_p, 0) < _min:
                raise FileNotFoundError(f"{_ds}: the ensemble dump {_p} is missing from the bucket (or smaller than expected)")
        _pp = f"witness_process/state/{_ds}_params.json"
        if _pp not in _have:
            raise FileNotFoundError(f"{_ds}: {_pp} is missing: run witness_process_molab first")
        _dst = os.path.join(WORK, "cache", f"wp_{_ds}_params.json")
        STORE.get_full(_pp, _dst)
        _js = json.load(open(_dst))
        if "no_two_hop" not in _js.get("variants", {}):
            raise ValueError(f"{_ds}: {_pp} has no fitted no_two_hop variant")
    wp.log(f"preflight OK: data for {DATASETS}; ensemble dumps and fitted witness-process parameters present")
    return CFG, DATASETS, RAW


@app.cell
def _(CFG, DATASETS, RAW, STORE, WORK, gc, json, os, rb, resource, time, wp):
    # ---- RUN: one dataset at a time; finished datasets are read back from the bucket -----------------------------------
    RESULTS = {}
    for _ds in DATASETS:
        _rel = f"results/{_ds}.json"
        if STORE.exists(_rel):
            STORE.pull(_rel)
            RESULTS[_ds] = json.load(open(STORE.lpath(_rel)))
            wp.log(f"{_ds}: finished earlier, read from the bucket")
            continue
        _t0 = time.time()
        RESULTS[_ds] = rb.run_dataset(wp.load_dataset(RAW, _ds), STORE, CFG, os.path.join(WORK, "cache"))
        _m = RESULTS[_ds]["test_MRR"]
        wp.log(f"{_ds}: done in {(time.time() - _t0) / 60:.1f} min; test MRR V0 {100 * _m['V0_ensemble']:.2f}, "
               f"V3 {100 * _m['V3_rev_act']:.2f}, V4 {100 * _m['V4_all']:.2f}; "
               f"peak RAM so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
        STORE.put("logs/run.log")
        gc.collect()
    return (RESULTS,)


@app.cell
def _(RESULTS, STORE, mo, os, rb, wp, zipfile):
    # ---- REPORT and ZIP ----------------------------------------------------------------------------------------------------
    REPORT = rb.report(RESULTS)
    _p = STORE.lpath("reports/REPORT.md")
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(REPORT)
    STORE.put("reports/REPORT.md")
    STORE.put("logs/run.log")
    _z = STORE.lpath("exports/reciprocal_bayes_results.zip")
    os.makedirs(os.path.dirname(_z), exist_ok=True)
    _root = STORE.lpath("")
    with zipfile.ZipFile(_z, "w", zipfile.ZIP_DEFLATED) as _zf:
        for _sub in ("results", "reports", "state", "logs"):
            for _dp, _, _fs in os.walk(os.path.join(_root, _sub)):
                for _fn in _fs:
                    _zf.write(os.path.join(_dp, _fn), os.path.relpath(os.path.join(_dp, _fn), _root))
    STORE.put("exports/reciprocal_bayes_results.zip")
    if "reciprocal_bayes/exports/reciprocal_bayes_results.zip" not in STORE.listing("reciprocal_bayes/exports"):
        raise RuntimeError("the results zip was written locally but is not listed in the bucket after upload")
    wp.log("report and zip uploaded: reciprocal_bayes/reports/REPORT.md, reciprocal_bayes/exports/reciprocal_bayes_results.zip")
    with open(_z, "rb") as _f:
        _dl = mo.download(_f.read(), filename="reciprocal_bayes_results.zip", label="Download the results zip")
    mo.vstack([_dl, mo.md(REPORT)])
    return


if __name__ == "__main__":
    app.run()
