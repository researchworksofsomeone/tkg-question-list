# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "lightgbm",
#     "huggingface_hub>=1.5",
# ]
# ///
# Closure cells for real-world event forecasting (ICEWS14, ICEWS18, ICEWS05-15, GDELT, YAGO, WIKI).
# One notebook, no buttons. Every result goes to your Hugging Face Storage Bucket. torch with CUDA is used for the
# neural cell (molab GPU machines have it).

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Closure cells for real-world event forecasting

    **Task.** Temporal knowledge graph forecasting: given everything that happened before day *t*, answer
    questions (subject, relation, ?, *t*), e.g. (Police (Nigeria), Arrest, ?, 2018-10-03). Six standard benchmarks:
    ICEWS14, ICEWS18, ICEWS05-15 (world news events), GDELT (news events every 15 minutes), YAGO and WIKI
    (encyclopaedic facts by year). Metric: time-aware filtered MRR and Hits@1/3/10, the protocol of the published
    tables we compare with.

    **Method.** Each candidate answer is described by *cells*, small exact statistics of the past (rule cells, repeat
    cells, two-hop cells, time-local popularity, name-quotient cells built from the entity's country and role) plus
    two *neural cells* trained on GPU (a ComplEx embedding and a recurrent graph forecaster of the RE-GCN design). A
    learned arbiter (LambdaRank) decides how much to trust each cell. The neural cells are trained only on facts before
    the time T0 from which the arbiter learns, so the arbiter never learns to trust a model that has memorised the
    answers (this leak was caught in testing); they are refitted on all training facts before valid/test are scored.

    **Arms.** `full`, and ablations that switch off one family of cells each: `no_neural`, `no_graph_cell`, `no_name_cells`,
    `no_two_hop`, `no_rule_cells`, `no_popularity`, `cells_only_recurrency`, `neural_only`. Every arm sees the same
    candidates. Results are split by slice: question about a triple seen before, a pair seen under another relation,
    a pair never seen together, or a subject with no history.

    **How to run.** Set HF_BUCKET and HF_TOKEN in the environment; just run the
    notebook top to bottom. There are no buttons and no time limit. It checks the bucket first and stops if
    it cannot write there. Each dataset is one unit: finished units are never repeated, and if you open this same
    notebook on several machines each one takes a dataset nobody else is running.

    **After a crash.** Inside each dataset every phase is checkpointed to the bucket every 10 minutes (both neural
    cells with their optimizer and random states, the arbiter's training rows, each fitted arbiter, the scoring
    stream). Run the notebook again and it continues from the last save; tested by killing a run 34 times, the result
    was identical to an uninterrupted run.

    **Time (estimate from CPU measurements, not measured on GPU).** ICEWS14 about 1 h, ICEWS18 about 3 h,
    ICEWS05-15 about 3 h, YAGO about 1.5 h, WIKI about 4 h, GDELT about 10-12 h: about 22-25 h on one machine.
    The log prints the measured time of every phase.

    **Where results go.** `hf://buckets/<bucket>/closure_events/`: `results/<dataset>.json` (all numbers, timings,
    config), `arrays/<dataset>.npz` (per-question reciprocal ranks and slices, for later tests), `reports/REPORT.md`
    (the comparison table), `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP -----------------------------------------------------------------------------------------------
    import os, sys, subprocess, importlib
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for _pkg in ("lightgbm",):
        try:
            importlib.import_module(_pkg)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=True)
    import marimo as mo
    import numpy as np
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SMOKE = os.environ.get("EV_SMOKE") == "1"   # offline test hook only; never set on molab
    print("device:", DEVICE, "| torch", torch.__version__, "| smoke test" if SMOKE else "")
    return DEVICE, SMOKE, mo, np, os


@app.cell
def _():
    # ---- LIBRARY (bucket, claims, downloads, closure cells) ------------------------------------------------------
    LIB_SRC = r'''
# ======================================================================================================
# CORE: logging, files, hashing, downloads, the Hugging Face Storage Bucket, claims
# ======================================================================================================
import os, sys, io, re, json, time, math, gc, hashlib, random, socket, threading, traceback, zipfile, tarfile, shutil
import subprocess
from types import SimpleNamespace
import numpy as np

_T0 = time.time()
_LOGF = None


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - _T0) / 60:6.1f}m] {msg}"
    print(line, flush=True)
    if _LOGF is not None:
        try:
            with open(_LOGF, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass


def set_logfile(path):
    global _LOGF
    os.makedirs(os.path.dirname(path), exist_ok=True)
    _LOGF = path


def atomic_write_bytes(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _clean_nan(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_nan(v) for v in o]
    return o


def jdump(obj, path):
    atomic_write_bytes(path, json.dumps(_clean_nan(obj), indent=1, default=_json_default).encode())


def jload(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def h64(x):
    """Stable signed 64-bit hash of any repr-able value (Python's hash() changes between runs)."""
    d = hashlib.blake2b(repr(x).encode(), digest_size=8).digest()
    return int.from_bytes(d, "little", signed=True)


def h64_array(strings):
    return np.fromiter((h64(s) for s in strings), dtype=np.int64, count=len(strings))


def rss_gb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return float("nan")


def trim_ram():
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def ram_guard(extra_gb, what, cap_gb=26.0):
    now = rss_gb()
    if np.isfinite(now) and now + extra_gb > cap_gb:
        raise MemoryError(f"{what}: would need {now:.1f} + {extra_gb:.1f} GB RAM > safe cap {cap_gb} GB; "
                          f"reduce the size in CFG instead of letting the kernel die.")


def disk_free_gb(path="."):
    try:
        st = shutil.disk_usage(path)
        return st.free / 1e9
    except OSError:
        return float("nan")


def dir_size_gb(path):
    tot = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot / 1e9


# ------------------------------------------------------------------------------------------------- downloads
def _url_override(url):
    """Test hook only: WC_URL_MAP (json) maps real URLs to local files when the notebook is tested offline."""
    m = os.environ.get("WC_URL_MAP")
    if not m:
        return url
    try:
        return json.loads(m).get(url, url)
    except ValueError:
        return url


def open_url_stream(url, timeout=60):
    """A readable byte stream for http(s) or a local path (test hook). Retries the connection 5 times."""
    url = _url_override(url)
    if url.startswith("file://") or os.path.exists(url):
        return open(url.replace("file://", ""), "rb")
    import urllib.request
    last = None
    for k in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "witness-closure-research/1.0"})
            return urllib.request.urlopen(req, timeout=timeout)
        except Exception as e:  # noqa: BLE001
            last = e
            log(f"  connection to {url} failed ({e}); retry {k + 1}/5")
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"could not open {url}: {last}")


def download(url, dst, expect_min_bytes=1, chunk=8 << 20):
    """Download with resume (HTTP Range) and retries. Returns dst. Raises with a clear message on failure."""
    url2 = _url_override(url)
    if os.path.exists(dst) and os.path.getsize(dst) >= expect_min_bytes:
        return dst
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    if url2.startswith("file://") or os.path.exists(url2):
        shutil.copyfile(url2.replace("file://", ""), dst)
        return dst
    import urllib.request
    part = dst + ".part"
    for attempt in range(8):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            req = urllib.request.Request(url2, headers={"User-Agent": "witness-closure-research/1.0",
                                                        **({"Range": f"bytes={have}-"} if have else {})})
            with urllib.request.urlopen(req, timeout=120) as r:
                total = r.headers.get("Content-Length")
                if have and r.status == 200:      # server ignored Range: start again
                    have = 0
                mode = "ab" if have else "wb"
                t0, got = time.time(), 0
                with open(part, mode) as f:
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
                        got += len(b)
                        if got % (512 << 20) < chunk:
                            log(f"    {os.path.basename(dst)}: {(have + got) / 1e9:.2f} GB "
                                f"({got / 1e6 / max(time.time() - t0, 1e-6):.1f} MB/s)")
            if os.path.getsize(part) >= expect_min_bytes:
                os.replace(part, dst)
                return dst
        except Exception as e:  # noqa: BLE001
            log(f"  download {url} attempt {attempt + 1}/8 failed: {e}")
            time.sleep(min(300, 15 * 2 ** attempt))
    raise RuntimeError(f"download failed after 8 attempts: {url}")


# ------------------------------------------------------------------------------------------------- the bucket
def parse_bucket_id(s):
    """Accepts 'owner/name', 'hf://buckets/owner/name' or 'https://huggingface.co/buckets/owner/name[/...]'."""
    s = (s or "").strip().rstrip("/")
    m = re.search(r"buckets/([^/]+)/([^/?#]+)", s)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    if re.fullmatch(r"[\w.\-]+/[\w.\-]+", s):
        return s
    return ""


class Store:
    """Mirror of WORK in a Hugging Face Storage Bucket (hf://buckets/<id>/<prefix>/...).
    Every result is written locally (atomic) and then uploaded at once. Files are pulled back on demand, so a
    new session or another machine continues where the last one stopped. `local_dir` is a test hook that uses a
    folder instead of the bucket."""

    NEVER = ("hf.json", ".tmp", ".part", ".lock")

    def __init__(self, work, bucket="", token="", prefix="witness_closure", local_dir=None):
        self.work, self.bucket, self.token, self.prefix = work, bucket, token, prefix
        self.local_dir, self.api, self.why = local_dir, None, ""
        self.n_up, self.bytes_up = 0, 0
        self._lock = threading.RLock()
        if local_dir:
            os.makedirs(local_dir, exist_ok=True)
            self.kind = "local-test-folder"
            return
        self.kind = "hf-bucket"
        if not (bucket and token):
            self.why = "no bucket id or token found"
            return
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
            if not hasattr(api, "batch_bucket_files"):
                raise ImportError("huggingface_hub >= 1.5 is needed for Storage Buckets")
            self.api = api
        except Exception as e:  # noqa: BLE001
            self.why = f"bucket client unavailable: {e}"

    @property
    def ok(self):
        return bool(self.local_dir) or self.api is not None

    def remote(self, rel):
        return f"{self.prefix}/{rel}"

    def _lpath(self, rel):
        return os.path.join(self.work, *rel.split("/"))

    def put(self, rel, retries=6):
        """Upload WORK/rel now (blocking, retried). Returns True on success."""
        if any(m in os.path.basename(rel) for m in self.NEVER):
            return False
        src = self._lpath(rel)
        if not os.path.exists(src):
            return False
        for k in range(retries):
            try:
                with self._lock:
                    if self.local_dir:
                        dst = os.path.join(self.local_dir, *self.remote(rel).split("/"))
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copyfile(src, dst + ".tmp")
                        os.replace(dst + ".tmp", dst)
                    else:
                        self.api.batch_bucket_files(self.bucket, add=[(src, self.remote(rel))], token=self.token)
                self.n_up += 1
                self.bytes_up += os.path.getsize(src)
                return True
            except Exception as e:  # noqa: BLE001
                log(f"  (upload of {rel} failed, retry {k + 1}/{retries}: {e})")
                time.sleep(5 * (k + 1))
        return False

    def put_tree(self, rel_dir):
        n = 0
        root = self._lpath(rel_dir)
        for r, _, files in os.walk(root):
            for f in files:
                rel = os.path.relpath(os.path.join(r, f), self.work).replace(os.sep, "/")
                n += bool(self.put(rel))
        return n

    def list(self, rel_prefix=""):
        """Relative paths (under prefix) of files in the bucket starting with rel_prefix."""
        out = []
        try:
            if self.local_dir:
                base = os.path.join(self.local_dir, *self.prefix.split("/"))
                for r, _, files in os.walk(base):
                    for f in files:
                        rel = os.path.relpath(os.path.join(r, f), base).replace(os.sep, "/")
                        if rel.startswith(rel_prefix) and not f.endswith(".tmp"):
                            out.append(rel)
                return out
            p = self.remote(rel_prefix).rstrip("/") if rel_prefix else self.prefix
            for item in self.api.list_bucket_tree(self.bucket, prefix=p, recursive=True, token=self.token):
                path = getattr(item, "path", "")
                if getattr(item, "type", "file") != "file" or not path.startswith(self.prefix + "/"):
                    continue
                rel = path[len(self.prefix) + 1:]
                if rel.startswith(rel_prefix):
                    out.append(rel)
        except Exception as e:  # noqa: BLE001
            log(f"  (bucket listing failed: {e})")
        return out

    def get(self, rel, force=False):
        """Bring WORK/rel from the bucket if it is not here. Returns True if the file exists locally after."""
        dst = self._lpath(rel)
        if os.path.exists(dst) and not force:
            return True
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            with self._lock:
                if self.local_dir:
                    src = os.path.join(self.local_dir, *self.remote(rel).split("/"))
                    if not os.path.exists(src):
                        return False
                    shutil.copyfile(src, dst + ".part")
                else:
                    from huggingface_hub import download_bucket_files
                    download_bucket_files(self.bucket, [(self.remote(rel), dst + ".part")], token=self.token)
            if os.path.exists(dst + ".part"):
                os.replace(dst + ".part", dst)
                return True
        except Exception as e:  # noqa: BLE001
            log(f"  (download of {rel} failed: {e})")
        return os.path.exists(dst)

    def get_many(self, rels, force=False):
        """Bring several files in one call (HF: one batched download). Returns how many exist locally after."""
        need = [r for r in rels if force or not os.path.exists(self._lpath(r))]
        if need and not self.local_dir:
            for i in range(0, len(need), 200):
                part = need[i:i + 200]
                for r in part:
                    os.makedirs(os.path.dirname(self._lpath(r)), exist_ok=True)
                try:
                    from huggingface_hub import download_bucket_files
                    with self._lock:
                        download_bucket_files(self.bucket, [(self.remote(r), self._lpath(r) + ".part") for r in part],
                                              token=self.token)
                except Exception as e:  # noqa: BLE001
                    log(f"  (batched download failed, falling back to single files: {e})")
                for r in part:
                    if os.path.exists(self._lpath(r) + ".part"):
                        os.replace(self._lpath(r) + ".part", self._lpath(r))
                    else:
                        self.get(r, force=True)
        else:
            for r in need:
                self.get(r, force=True)
        return sum(os.path.exists(self._lpath(r)) for r in rels)

    def get_tree(self, rel_prefix):
        return self.get_many(self.list(rel_prefix))

    def delete(self, rel):
        try:
            if self.local_dir:
                p = os.path.join(self.local_dir, *self.remote(rel).split("/"))
                if os.path.exists(p):
                    os.remove(p)
            else:
                self.api.batch_bucket_files(self.bucket, delete=[self.remote(rel)], token=self.token)
            return True
        except Exception as e:  # noqa: BLE001
            log(f"  (delete of {rel} failed: {e})")
            return False

    def write_json(self, rel, obj):
        jdump(obj, self._lpath(rel))
        return self.put(rel)

    def read_json(self, rel, default=None, fresh=False):
        if fresh and os.path.exists(self._lpath(rel)):
            os.remove(self._lpath(rel))
        if not self.get(rel):
            return default
        return jload(self._lpath(rel), default)

    def probe(self, host):
        """Write, list, read back and delete a probe file. Returns (ok, message)."""
        if not self.ok:
            return False, self.why
        rel = f"_probe/{host}.txt"
        payload = f"probe {host} {time.time()}".encode()
        try:
            atomic_write_bytes(self._lpath(rel), payload)
            if not self.put(rel, retries=3):
                return False, "upload failed"
            listed = rel in self.list("_probe/")
            os.remove(self._lpath(rel))
            if not self.get(rel):
                return False, "read-back failed"
            with open(self._lpath(rel), "rb") as f:
                same = f.read() == payload
            self.delete(rel)
            os.remove(self._lpath(rel))
            if not same:
                return False, "read-back content differs"
            return True, f"write, list ({'listed' if listed else 'not listed yet'}), read-back and delete all worked"
        except Exception as e:  # noqa: BLE001
            return False, f"probe error: {e}"


def find_credentials(work, nb_dir):
    """HF bucket id and token: environment (HF_BUCKET, HF_TOKEN) first, then an hf.json file
    ({"bucket": "...", "token": "..."}) in the working folder, the notebook folder or the home folder."""
    bucket = parse_bucket_id(os.environ.get("HF_BUCKET", ""))
    token = os.environ.get("HF_TOKEN", "").strip()
    src = "environment"
    if not (bucket and token):
        for d in (work, nb_dir, os.path.expanduser("~")):
            p = os.path.join(d, "hf.json")
            j = jload(p)
            if j:
                bucket = bucket or parse_bucket_id(j.get("bucket", ""))
                token = token or str(j.get("token", "")).strip()
                src = p
                if bucket and token:
                    break
    return bucket, token, src


# ------------------------------------------------------------------------------------------------- claims
class Claims:
    """Lets several machines run this same notebook without doing the same unit twice.
    A claim is claims/<unit>.json = {host, t_start, t_beat, attempt}. A claim whose heartbeat is older than
    `stale_min` minutes is considered abandoned (the machine stopped) and may be taken over."""

    def __init__(self, store, host, stale_min=40):
        self.store, self.host, self.stale = store, host, stale_min * 60
        self.mine = {}
        self._stop = threading.Event()
        threading.Thread(target=self._beat, daemon=True, name="claim-heartbeat").start()

    def _rel(self, unit):
        return f"claims/{unit}.json"

    def holder(self, unit):
        c = self.store.read_json(self._rel(unit), fresh=True)
        if not c:
            return None
        if time.time() - c.get("t_beat", 0) > self.stale:
            return None
        return c

    def try_claim(self, unit, attempt):
        c = self.holder(unit)
        if c and c.get("host") != self.host:
            return False
        rec = dict(host=self.host, t_start=time.time(), t_beat=time.time(), attempt=attempt)
        self.store.write_json(self._rel(unit), rec)
        if not self.store.local_dir:
            time.sleep(8)  # let a simultaneous claimer write too, then the earlier claim wins
        c2 = self.store.read_json(self._rel(unit), fresh=True) or {}
        if c2.get("host") != self.host:
            return False
        self.mine[unit] = rec
        return True

    def release(self, unit):
        self.mine.pop(unit, None)
        self.store.delete(self._rel(unit))
        p = self.store._lpath(self._rel(unit))
        if os.path.exists(p):
            os.remove(p)

    def _beat(self):
        while not self._stop.wait(300):
            for unit, rec in list(self.mine.items()):
                rec["t_beat"] = time.time()
                try:
                    self.store.write_json(self._rel(unit), rec)
                except Exception:  # noqa: BLE001
                    pass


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


# ------------------------------------------------------------------------------------------------- strong neural cell
# A recurrent relational graph forecaster in plain PyTorch (no DGL), following the RE-GCN design (Li et al., SIGIR 2021):
# entity states evolve over the last k snapshots with a composition R-GCN and a time gate, relation states with a GRU,
# and a ConvTransE decoder scores every entity. Used here as the neural cell, never as our contribution.
import time
import numpy as np


def _torch():
    import torch
    return torch


class RecurrentGraphForecaster:
    def __init__(self, NE, NR2, dim=200, k=3, layers=2, channels=50, dropout=0.2, device="cpu", seed=0):
        torch = _torch()
        nn = torch.nn
        torch.manual_seed(seed)
        self.rs = np.random.RandomState(seed)   # its own generator for the order of training steps (seeded, saved)
        self.NE, self.NR2, self.dim, self.k, self.L, self.device = NE, NR2, dim, k, layers, device

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.E0 = nn.Parameter(torch.empty(NE, dim)); nn.init.xavier_normal_(s.E0)
                s.R0 = nn.Parameter(torch.empty(NR2, dim)); nn.init.xavier_normal_(s.R0)
                s.Wn = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(layers)])
                s.Ws = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(layers)])
                s.Wg = nn.Linear(dim, dim)
                s.rgru = nn.GRUCell(2 * dim, dim)
                s.bn0, s.bn1, s.bn2 = nn.BatchNorm1d(2), nn.BatchNorm1d(channels), nn.BatchNorm1d(dim)
                s.conv = nn.Conv1d(2, channels, 3, padding=1)
                s.fc = nn.Linear(channels * dim, dim)
                s.drop = nn.Dropout(dropout)
        self.net = Net().to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)

    # snapshots: dict t -> int64 array (n, 3) of (s, r, o) with inverse relations included
    def evolve(self, snaps, t):
        torch = _torch()
        F = torch.nn.functional
        n = self.net
        H = F.normalize(n.E0)
        R = n.R0
        for tau in range(max(0, t - self.k), t):
            g = snaps.get(tau)
            if g is None or not len(g):
                continue
            g = torch.as_tensor(g, device=self.device)
            s, r, o = g[:, 0], g[:, 1], g[:, 2]
            # relation evolution: mean state of entities touching r
            agg = torch.zeros(self.NR2, self.dim, device=self.device).index_add_(0, r, H[s])
            cnt = torch.zeros(self.NR2, device=self.device).index_add_(0, r, torch.ones_like(r, dtype=H.dtype)).clamp(min=1)
            R = F.normalize(n.rgru(torch.cat([n.R0, agg / cnt[:, None]], 1), R))
            deg = torch.zeros(self.NE, device=self.device).index_add_(0, o, torch.ones_like(o, dtype=H.dtype)).clamp(min=1)
            X = H
            for l in range(self.L):
                msg = n.Wn[l](X[s] + R[r])
                X2 = torch.zeros_like(X).index_add_(0, o, msg) / deg[:, None] + n.Ws[l](X)
                X = F.rrelu(X2) if l < self.L - 1 else X2
                X = n.drop(X)
            X = F.normalize(X)
            U = torch.sigmoid(n.Wg(H))
            H = U * X + (1 - U) * H
        return H, R

    def decode(self, H, R, s, r):
        torch = _torch()
        n = self.net
        x = torch.stack([H[s], R[r]], 1)                  # (b, 2, d)
        x = n.drop(n.bn0(x))
        x = torch.relu(n.bn1(n.conv(x)))
        x = n.drop(x).flatten(1)
        x = torch.relu(n.bn2(n.fc(x)))
        return x @ H.T

    def fit(self, snaps, t_lo, t_hi, epochs, log, batch=4096, ck=None, name="graph"):
        """Train on target steps t_lo <= t < t_hi (each step uses only snapshots before it).
        With a PhaseCkpt `ck`: a finished fit is loaded instead of rerun, and an unfinished one resumes from its last
        epoch-end save (weights, Adam state, epoch and every random state), so the result is the same as without a stop."""
        torch = _torch()
        steps = [t for t in range(t_lo, t_hi) if t in snaps and len(snaps[t])]
        t0 = time.time()
        ep0 = 0
        if ck is not None:
            done = ck.load(name + "_done")
            if done is not None:
                self.net.load_state_dict(done["net"]); self.opt.load_state_dict(done["opt"]); set_rng_state(done["rng"]); self.rs.set_state(done["rs"])
                log(f"    graph forecaster: {name} already finished, loaded from the bucket")
                return
            st = ck.load(name)
            if st is not None:
                self.net.load_state_dict(st["net"]); self.opt.load_state_dict(st["opt"]); set_rng_state(st["rng"]); self.rs.set_state(st["rs"])
                ep0 = st["epoch"]
                log(f"    graph forecaster: {name} resumed after epoch {ep0}/{epochs}")
        for ep in range(ep0, epochs):
            self.net.train()
            tot = 0.0
            for t in self.rs.permutation(steps):
                H, R = self.evolve(snaps, t)
                g = torch.as_tensor(snaps[t], device=self.device)
                for i in range(0, len(g), batch):
                    b = g[i:i + batch]
                    loss = torch.nn.functional.cross_entropy(self.decode(H, R, b[:, 0], b[:, 1]), b[:, 2])
                    self.opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                    self.opt.step()
                    tot += float(loss.detach())
                    if i + batch < len(g):
                        H, R = self.evolve(snaps, t)
            if ep % 5 == 0 or ep == epochs - 1:
                log(f"    graph forecaster epoch {ep + 1}/{epochs}: loss {tot / max(len(steps), 1):.3f} ({time.time() - t0:.0f}s)")
            if ck is not None and ep + 1 < epochs and ck.due(name):
                ck.save(name, dict(net=self.net.state_dict(), opt=self.opt.state_dict(), epoch=ep + 1, rng=rng_state(), rs=self.rs.get_state()))
        if ck is not None:
            ck.save(name + "_done", dict(net=self.net.state_dict(), opt=self.opt.state_dict(), rng=rng_state(),
                                         rs=self.rs.get_state()))

    def scores_at(self, snaps, t, s, r):
        """Softmax scores over all entities for questions (s, r) at step t, from snapshots before t."""
        torch = _torch()
        self.net.eval()
        with torch.no_grad():
            H, R = self.evolve(snaps, t)
            out = torch.softmax(self.decode(H, R, torch.as_tensor(s, device=self.device),
                                            torch.as_tensor(r, device=self.device)), 1)
        return out.float().cpu().numpy()


def snapshots(facts):
    """facts (n, 4) with inverse relations -> dict t -> (m, 3)."""
    o = np.argsort(facts[:, 3], kind="stable")
    f = facts[o]
    cut = np.flatnonzero(np.diff(f[:, 3])) + 1
    return {int(p[0, 3]): p[:, :3].copy() for p in np.split(f, cut)}
'''
    import types as _types
    ev = _types.ModuleType("ev")
    exec(compile(LIB_SRC, "ev_lib", "exec"), ev.__dict__)
    return (ev,)


@app.cell
def _(SMOKE, os):
    # ---- CONFIG (fixed before seeing any test result; no tuning on test) -------------------------------------------
    CFG = dict(
        datasets=["ICEWS14", "ICEWS18", "ICEWS05-15", "YAGO", "WIKI", "GDELT"],
        prefix="closure_events",
        seed=0,
        lam=0.03,                     # recency decay of rule cells, per time step
        window=7,                     # time steps for the popularity cells
        hist_cap=5000,                # most recent events of a subject that the cells read
        hop_k=30,                     # partners and partner events read by the two-hop cell
        n_cand=300,                   # candidates per question (plus every object seen with the subject)
        ranker_train_quantile=0.75,   # T0: neural cell trained before it, arbiter learns from questions after it
        conf_queries=60000,
        ranker_queries=20000,
        trees=400,
        ranker_seeds=3,
        multi_seed_arms=["full", "no_neural"],
        neural=True,
        neural_refit=True,            # refit the neural cell on all training facts before scoring valid/test
        dim=500,
        epochs=100,
        graph=True,                   # recurrent graph forecaster as a second neural cell (RE-GCN design, plain PyTorch)
        graph_dim=200,
        graph_k=3,
        graph_epochs=30,
        graph_refit_epochs=10,
        ckpt_every_min=10,            # checkpoints inside a dataset: at most this many minutes are redone after a stop
    )
    if SMOKE:
        CFG.update(datasets=["ICEWS14"], prefix="closure_events_smoke", ranker_queries=2000, conf_queries=5000,
                   trees=50, ranker_seeds=2, dim=32, epochs=2, graph_dim=32, graph_epochs=1, graph_refit_epochs=1,
                   ckpt_every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
    return (CFG,)


@app.cell
def _(CFG, ev, os):
    # ---- BUCKET: credentials, probe (stops here if results could not be saved) ------------------------------------
    import socket
    WORK = os.path.abspath(os.environ.get("EV_WORK", "ev_work"))
    os.makedirs(WORK, exist_ok=True)
    HOST = f"{socket.gethostname()}-{os.getpid()}"
    _local = os.environ.get("EV_LOCAL_BUCKET")   # a folder to use instead of a bucket
    # Settings you supply: HF_BUCKET (owner/name of a Hugging Face storage bucket you can write to) and HF_TOKEN. Or set the
    # *_LOCAL_BUCKET variable below to a folder; then nothing is uploaded and no account is needed.
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _b, _t, _src = ev.find_credentials(WORK, os.getcwd())
    STORE = ev.Store(WORK, _b, _t, prefix=CFG["prefix"], local_dir=_local)
    ev.set_logfile(os.path.join(WORK, "logs", f"{HOST}.log"))
    _ok, _msg = STORE.probe(HOST)
    ev.log(f"bucket {'(test folder)' if _local else _b} from {_src}: {'OK' if _ok else 'FAILED'} - {_msg}")
    if not _ok:
        raise RuntimeError("The Hugging Face bucket is not writable, so results would be lost. Set HF_BUCKET and "
                           "HF_TOKEN (molab secrets) or put hf.json next to the notebook, then run again. " + _msg)
    CLAIMS = ev.Claims(STORE, HOST)
    return CLAIMS, HOST, STORE, WORK


@app.cell
def _(STORE, WORK, ev, os):
    # ---- DATA: one public archive, the RE-GCN splits that every compared paper uses --------------------------------
    RAW = ev.fetch_data(os.path.join(WORK, "data"), ev.download, ev.log)
    for _name in ("ICEWS14", "ICEWS18", "ICEWS05-15", "GDELT", "YAGO", "WIKI"):
        _src, _folder, _ = ev.DATASETS[_name]
        _p = os.path.join(RAW, _folder, "test.txt")
        ev.log(f"  {_name}: {'ok' if os.path.exists(_p) else 'MISSING'}")
    return (RAW,)


@app.cell
def _(CFG, CLAIMS, DEVICE, HOST, RAW, STORE, ev, np, os):
    # ---- RUN: one unit per dataset; skips finished ones, takes over abandoned ones ----------------------------------
    import traceback, gc
    DONE = {}
    for _name in CFG["datasets"]:
        _rel = f"results/{_name}.json"
        _prev = STORE.read_json(_rel)
        if _prev and _prev.get("cfg", {}).get("dim") == CFG["dim"] and "error" not in _prev:
            ev.log(f"{_name}: already done, skipped"); DONE[_name] = _prev; continue
        if not CLAIMS.try_claim(_name, 1):
            ev.log(f"{_name}: another machine is running it, skipped"); continue
        try:
            ev.log(f"{_name}: start on {HOST}")
            _D = ev.load_dataset(RAW, _name)
            _cfg = dict(CFG); _cfg.pop("datasets"); _every = _cfg.pop("ckpt_every_min")
            _ck = ev.PhaseCkpt(STORE, _name, _cfg, every_min=_every, log=ev.log)
            _sum, _arr = ev.run_dataset(_D, _cfg, ev.log, device=DEVICE, ck=_ck)
            _sum["host"] = HOST
            _p = os.path.join(STORE.work, "arrays", f"{_name}.npz")
            os.makedirs(os.path.dirname(_p), exist_ok=True)
            np.savez_compressed(_p + ".tmp.npz", **_arr); os.replace(_p + ".tmp.npz", _p)
            STORE.put(f"arrays/{_name}.npz")
            if not STORE.write_json(_rel, _sum):
                raise RuntimeError("upload of the result failed")
            DONE[_name] = _sum
            _f = _sum["results"]["test"]["full"]
            ev.log(f"{_name}: done in {_sum['timing']['total_s'] / 60:.1f} min; test MRR full {_f['MRR']:.4f}")
        except Exception as _e:  # noqa: BLE001
            STORE.write_json(f"results/{_name}.error.json", dict(error=repr(_e), traceback=traceback.format_exc(), host=HOST))
            ev.log(f"{_name}: FAILED {_e!r} (traceback in results/{_name}.error.json)")
        finally:
            CLAIMS.release(_name)
            STORE.put(f"logs/{HOST}.log")
            gc.collect()
    return (DONE,)


@app.cell
def _(CFG, DONE, STORE, ev, mo):
    # ---- REPORT: every dataset in the bucket against the published best -------------------------------------------
    PUBLISHED = {  # time-aware filtered test MRR (x100) as printed in the papers; see notebook #51 for sources
        "ICEWS14": {"TLogic": 42.5, "TiRGN": 44.0, "DiffuTKG": 47.6, "NADEx (2026)": 49.0, "FreqDiff (2026)": 50.9},
        "ICEWS18": {"TLogic": 29.6, "TiRGN": 33.7, "DiffuTKG": 35.7, "NADEx (2026)": 36.8, "FreqDiff (2026)": 36.9},
        "ICEWS05-15": {"TiRGN": 50.0, "CognTKE": 53.1, "NADEx (2026)": 52.2, "FreqDiff (2026)": 54.7},
        "GDELT": {"TiRGN": 21.7, "Recurrency (2024)": 24.5, "NADEx (2026)": 23.7, "FreqDiff (2026)": 25.0},
        "YAGO": {"TiRGN": 88.0, "TLogic": 76.5, "Recurrency (2024)": 90.9},
        "WIKI": {"TiRGN": 81.7, "TLogic": 82.3, "Recurrency (2024)": 81.5},
    }
    _rows = ["| dataset | full | no_neural | no_name_cells | neural_only | best published | gap | new-pair slice (full) |",
             "|---|---|---|---|---|---|---|---|"]
    _res = {n: (DONE.get(n) or STORE.read_json(f"results/{n}.json")) for n in CFG["datasets"]}
    for _n, _r in _res.items():
        if not _r:
            _rows.append(f"| {_n} | not run yet | | | | | | |"); continue
        _t = _r["results"]["test"]
        _best = max(PUBLISHED[_n].items(), key=lambda kv: kv[1])
        _g = lambda a: f"{100 * _t[a]['MRR']:.2f}" if a in _t else "-"
        _ci = _t["full"].get("MRR_CI95", [float("nan")] * 2)
        _np = _t["full"].get("slices", {}).get("unseen_pair", {})
        _rows.append(f"| {_n} | {_g('full')} [{100 * _ci[0]:.1f}, {100 * _ci[1]:.1f}] | {_g('no_neural')} | {_g('no_name_cells')} | "
                     f"{_g('neural_only')} | {_best[1]:.1f} ({_best[0]}) | {100 * _t['full']['MRR'] - _best[1]:+.2f} | "
                     f"{100 * _np.get('MRR', float('nan')):.2f} ({100 * _np.get('share', float('nan')):.0f}% of questions) |")
    REPORT = "# Closure cells: event forecasting results (test, time-aware filtered MRR x100)\n\n" + "\n".join(_rows)
    _p = STORE._lpath("reports/REPORT.md")
    ev.atomic_write_bytes(_p, REPORT.encode())
    STORE.put("reports/REPORT.md")
    mo.md(REPORT)
    return


if __name__ == "__main__":
    app.run()
