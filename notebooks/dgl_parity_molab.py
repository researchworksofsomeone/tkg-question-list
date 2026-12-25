# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "pandas",
#     "tqdm",
#     "torch",
#     "huggingface_hub>=1.5",
# ]
# ///
# Graph-library parity on the GPU: DGL stand-in vs native DGL on trained FreqDiff checkpoints. No buttons, no time limit, no
# retries. Every result goes to the Hugging Face bucket.

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Graph-library parity on the GPU: our DGL / torch_scatter stand-in vs native DGL (FreqDiff test pass)

    **Why.** DGL has no build for the RTX Pro 6000 (Blackwell, sm_120), so every FreqDiff / NADEx / CognTKE / TiRGN
    run used our plain-PyTorch stand-in for DGL and torch_scatter. Earlier we checked it against native DGL on CPU
    only. This is the check on the GPU we actually used.

    **What runs.** Trained FreqDiff best-validation checkpoints from our reproduction (ICEWS14 seeds 2026, 1, 2, 3 and
    ICEWS18 seed 1, read from the bucket) are tested with the authors' own `--test` path three ways:
    1. stand-in on the **GPU** (this machine's torch), which is how every reported number was produced;
    2. stand-in on the CPU (same torch);
    3. **native DGL 2.4 + torch_scatter** on the CPU, in a separate conda environment (torch 2.3, the newest torch
       with a DGL build), installed here with micromamba.
    All diffusion noise is drawn from one fixed CPU generator and moved to the device, so the three runs see identical
    noise; dropout is off at test time. Differences can only come from the graph library or floating-point order.
    The notebook also tries native DGL on the GPU (DGL's CUDA build for torch 2.3) and records whether it can run on
    this card at all.

    **Reported.** Per checkpoint: test MRR of each run, the share of the 14,742 / 99,090 questions whose filtered rank is
    identical between runs, and the largest reciprocal-rank difference. Measured locally (CPU): stand-in and native
    DGL give identical ranks on all 14,742 ICEWS14 questions (seed 1, MRR 43.95 both).

    **Time.** About 1 to 1.5 h: environment 5-10 min; ICEWS14 about 2-3 min per CPU run; ICEWS18 about 20-30 min
    per CPU run; GPU runs take seconds to minutes. Each finished run is saved to the bucket and skipped on a restart.

    **Results** in `hf://buckets/<bucket>/dgl_parity/`: `arrays/`, `results/dgl_parity.json`, `reports/REPORT.md`, `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP -----------------------------------------------------------------------------------------------
    import os, sys, subprocess, importlib, importlib.util, socket, time, json, pickle, zipfile
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _need = {"tqdm": "tqdm", "pandas": "pandas", "scipy": "scipy", "huggingface_hub": "huggingface_hub>=1.5"}
    _missing = [_spec for _mod, _spec in _need.items() if importlib.util.find_spec(_mod) is None]
    from importlib.metadata import version as _version
    if importlib.util.find_spec("huggingface_hub") and tuple(int(x) for x in _version("huggingface_hub").split(".")[:2]) < (1, 5):
        _missing.append("huggingface_hub>=1.5")
    if _missing:
        print("installing", _missing, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *_missing], check=True)
        importlib.invalidate_caches()
    import marimo as mo
    import numpy as np
    import torch
    if not torch.cuda.is_available() and os.environ.get("AUD_ALLOW_CPU") != "1":
        raise RuntimeError("No GPU is visible. Attach a GPU to this molab session and run again.")
    WORK = os.path.abspath(os.environ.get("AUD_WORK", "bestofk_work"))
    os.makedirs(WORK, exist_ok=True)
    HOST = f"{socket.gethostname()}-{os.getpid()}"
    _gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (offline code test)"
    print(f"GPU {_gpu} | torch {torch.__version__} | work folder {WORK}", flush=True)
    return HOST, WORK, importlib, mo, np, os, pickle, sys, time, torch, zipfile


@app.cell
def _(WORK, importlib, os, sys):
    # ---- LIBRARIES: the event library that trained the checkpoints (verbatim) and the audit library ----------------------
    EV_SRC = r'''# ======================================================================================================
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


DUMP_CANDIDATES = False   # default; a run that needs the candidate dumps sets cfg["dump_candidates"]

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
ARMS_ALL = {  # arm -> features switched off (zeroed); every arm sees the same candidate set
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
DEFAULT_ARMS = ["full", "no_neural"]   # the main runs; the ablation run sets cfg["arms"]
ARMS = {a: ARMS_ALL[a] for a in DEFAULT_ARMS}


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
    ARMS = {a: ARMS_ALL[a] for a in cfg.get("arms", DEFAULT_ARMS)}          # arms fitted by this run
    DUMP_CANDIDATES = bool(cfg.get("dump_candidates", False))               # per-question candidates and scores
    rng = np.random.default_rng(cfg["seed"])
    t_start = time.time()
    M = EventCells(D, lam=cfg["lam"], window=cfg["window"], hist_cap=cfg["hist_cap"], hop_k=cfg["hop_k"],
                   n_cand=cfg["n_cand"], log=log)
    tfirst = int(min(M.va[:, 3].min(), M.te[:, 3].min()))
    T0 = int(np.quantile(M.tr[:, 3], cfg["ranker_train_quantile"]))   # neural cell sees only facts before T0
    # time-respecting cross-fitting (#67): the arbiter learns from questions in [T0, tfirst), split into K blocks by
    # day; before each block the neural cells are retrained (warm graph, fresh ComplEx) on every fact before it, so
    # each question's neural cells are out of sample and the arbiter can use K times more questions without a leak
    K = int(cfg.get("crossfit_folds", 1))
    bounds = [int(b) for b in np.linspace(T0, tfirst, K + 1)[:-1]] if K > 1 else [T0]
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

    def fold_models(k):
        """Neural cells for cross-fitting block k >= 1: trained on all facts before bounds[k]."""
        b = bounds[k]
        if cfg["neural"]:
            M.set_embedding(train_complex(M.tr[M.tr[:, 3] < b], M.NE, M.NR2, cfg["dim"], cfg["epochs"], device,
                                          cfg["seed"], log, ck=ck, name=f"complex_cf{k}"))
        if G is not None:
            G.fit(snaps, 1, b, cfg.get("graph_cf_epochs", cfg["graph_refit_epochs"]), log, ck=ck, name=f"graph_cf{k}")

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
            if X is None:                    # one buffer, no per-arm copies (RAM: rows x features x 4 bytes once)
                X, Y = np.vstack(TX), np.concatenate(TY)
                TX.clear()
            cols = [fidx[f] for f in drop]
            saved = X[:, cols].copy() if cols else None
            if cols:
                X[:, cols] = 0
            Xa = X
            nseed = cfg["ranker_seeds"] if arm in cfg["multi_seed_arms"] else 1
            models[arm] = [lgb.LGBMRanker(objective="lambdarank", n_estimators=cfg["trees"], learning_rate=0.05,
                                          num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
                                          colsample_bytree=0.9, random_state=cfg["seed"] + j, verbose=-1,
                                          deterministic=True, force_row_wise=True)
                           .fit(Xa, Y, group=TG) for j in range(nseed)]
            if cols:
                X[:, cols] = saved
            del Xa, saved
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
        if G is not None:                      # replay the warm-started graph chain up to the refit
            for k in range(1, len(bounds)):
                G.fit(snaps, 1, bounds[k], cfg.get("graph_cf_epochs", cfg["graph_refit_epochs"]), log, ck=ck, name=f"graph_cf{k}")
        at_tfirst()
    elif t_begin > bounds[0]:                  # resumed inside the cross-fitting blocks: restore the block's cells
        for k in range(1, len(bounds)):
            if bounds[k] <= t_begin:
                fold_models(k)
    t0 = time.time()
    for t in range(t_begin, D["NT"]):
        if t in bounds[1:] and t < tfirst:
            fold_models(bounds.index(t))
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
            if DUMP_CANDIDATES:
                out[k].setdefault("cand", []).append((int(s), int(rh), int(o), int(t), sel[keep].astype(np.int32)))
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
                if DUMP_CANDIDATES:
                    o_.setdefault("cand_score", []).append(scores["full"][cuts[i]:cuts[i + 1]].astype(np.float32))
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
        if out[k].get("cand"):
            arrays[f"{k}_cand"] = out[k]["cand"]
            arrays[f"{k}_cand_score"] = out[k]["cand_score"]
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


# ------------------------------------------------------------------------------------------------- FreqDiff as a cell
# Runs the official FreqDiff code (EMNLP 2026, MIT licence, github.com/AONE-NLP/FreqDiff) unchanged, with three
# adapters: (1) plain-PyTorch stand-ins for the DGL / torch_scatter / fitlog calls it makes, (2) its two per-time
# history inputs computed in memory with the exact semantics of the authors' preprocessing scripts (tri2seq.py and
# unseen_event.py) instead of tens of GB of files, (3) a dump of its score for the top-K candidates of every valid and
# test question from the best checkpoint, which the arbiter uses as the neural cell.
import os, sys, re, time, types, argparse, subprocess, json, pickle, random, shutil
import numpy as np


def _prepare_data(repo, ds, log):
    d = os.path.join(repo, "data", ds)
    need = ("train.txt", "valid.txt", "test.txt", "entity2id.txt", "relation2id.txt", "stat.txt")
    missing = [f for f in need if not os.path.exists(os.path.join(d, f))]
    if missing:   # first use, or an extraction cut short by a crash: (re-)extract the whole archive
        import zipfile
        zp = os.path.join(repo, "data", f"{ds}.zip")
        if not os.path.exists(zp) and os.path.isdir(os.path.join(repo, ".git")):   # restore it from the pinned clone
            subprocess.run(["git", "-C", repo, "checkout", "-q", FREQDIFF_COMMIT, "--", f"data/{ds}.zip"], check=False)
        if not os.path.exists(zp):
            raise FileNotFoundError(f"FreqDiff archive {zp} is missing (needed because {d} lacks {missing})")
        with zipfile.ZipFile(zp) as z:
            z.extractall(d)
        log(f"    extracted {ds}.zip (missing before: {missing})")
    if not os.path.exists(os.path.join(d, "e-w-graph.txt")) and os.path.exists(os.path.join(d, "ent2word.py")):   # ICEWS05-15 ships ent2word.py but not its output
        import runpy, contextlib, io as _io   # run in this process (no dependence on the interpreter's path)
        cwd = os.getcwd()
        try:
            os.chdir(d)
            with contextlib.redirect_stdout(_io.StringIO()):
                runpy.run_path(os.path.join(d, "ent2word.py"), run_name="__main__")
        finally:
            os.chdir(cwd)
        log(f"    built e-w-graph.txt for {ds} with the authors' ent2word.py")
    sp_ = os.path.join(d, "stat.txt")       # ICEWS05-15's stat.txt has 3 fields; the authors' loader expects 2
    with open(sp_) as fh:
        f = fh.readline().strip().split("\t")
    if len(f) != 2:
        with open(sp_, "w") as fh:
            fh.write(f"{f[0]}\t{f[1]}\n")
        log(f"    {ds}: stat.txt trimmed to 'entities<TAB>relations' (it had {len(f)} fields)")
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



FD_SHIMS = {'torch_scatter/__init__.py': 'import torch\n\n\ndef scatter_sum(src, index, dim=-1, out=None, dim_size=None):\n    dim = dim if dim >= 0 else src.dim() + dim\n    index = index.long()\n    if index.dim() < src.dim():\n        shape = [1] * src.dim(); shape[dim] = -1\n        index = index.view(shape).expand_as(src)\n    size = list(src.shape)\n    size[dim] = int(index.max()) + 1 if dim_size is None else dim_size\n    res = torch.zeros(size, dtype=src.dtype, device=src.device)\n    return res.scatter_add_(dim, index, src)\n\n\nscatter_add = scatter_sum\n', 'dgl/__init__.py': '"""Minimal plain-PyTorch stand-in for the few DGL graph operations the FreqDiff/DiffuTKG/NADEx code uses\n(DGLGraph, ndata/edata, apply_edges, update_all with a sum reducer, in_degrees). DGL has no wheels for recent PyTorch."""\nimport torch\nfrom . import function  # noqa: F401\n\n\nclass _Frame(dict):\n    def update(self, *a, **k):\n        dict.update(self, *a, **k)\n\n\nclass _Batch:\n    def __init__(self, data, src=None, dst=None):\n        self.data, self.src, self.dst = data, src, dst\n\n\nclass _View(dict):\n    def __init__(self, frame, idx):\n        super().__init__()\n        self._f, self._i = frame, idx\n\n    def __getitem__(self, k):\n        return self._f[k][self._i]\n\n\nclass DGLGraph:\n    def __init__(self):\n        self._n = 0\n        self._src = torch.zeros(0, dtype=torch.long)\n        self._dst = torch.zeros(0, dtype=torch.long)\n        self.ndata, self.edata = _Frame(), _Frame()\n\n    def add_nodes(self, n):\n        self._n += int(n)\n\n    def add_edges(self, src, dst):\n        self._src = torch.cat([self._src, torch.as_tensor(src, dtype=torch.long).view(-1)])\n        self._dst = torch.cat([self._dst, torch.as_tensor(dst, dtype=torch.long).view(-1)])\n\n    def number_of_nodes(self):\n        return self._n\n\n    num_nodes = number_of_nodes\n\n    def number_of_edges(self):\n        return len(self._src)\n\n    def in_degrees(self, v=None):\n        d = torch.bincount(self._dst, minlength=self._n).to(self._dst.device)\n        if v is None:\n            return d\n        return d[torch.as_tensor(list(v) if isinstance(v, range) else v, dtype=torch.long, device=d.device)]\n\n    def apply_edges(self, func):\n        out = func(_Batch(self.edata, _View(self.ndata, self._src), _View(self.ndata, self._dst)))\n        self.edata.update(out)\n\n    def update_all(self, message_func, reduce_func, apply_node_func=None):\n        msgs = message_func(_Batch(self.edata, _View(self.ndata, self._src), _View(self.ndata, self._dst)))\n        m = msgs[reduce_func.msg]\n        agg = torch.zeros((self._n,) + tuple(m.shape[1:]), dtype=m.dtype, device=m.device).index_add_(0, self._dst.to(m.device), m)\n        self.ndata[reduce_func.out] = agg\n        if apply_node_func is not None:\n            self.ndata.update(apply_node_func(_Batch(self.ndata)))\n\n    def to(self, device, *a, **k):\n        self._src, self._dst = self._src.to(device), self._dst.to(device)\n        for fr in (self.ndata, self.edata):\n            for key, v in list(fr.items()):\n                if torch.is_tensor(v):\n                    fr[key] = v.to(device)\n        return self\n\n    @property\n    def device(self):\n        return self._src.device\n\n\ndef graph(data, num_nodes=None, **k):\n    g = DGLGraph()\n    s, d = data\n    g.add_nodes(num_nodes if num_nodes is not None else int(max(max(s), max(d))) + 1)\n    g.add_edges(s, d)\n    return g\n', 'dgl/function.py': 'class _Sum:\n    def __init__(self, msg, out):\n        self.msg, self.out = msg, out\n\n\ndef sum(msg, out):  # noqa: A001\n    return _Sum(msg, out)\n', 'fitlog/__init__.py': "# Stand-in for the fitlog experiment-tracking package, which FreqDiff imports only to record hyperparameters and\n# metrics in its own dashboard. The run's metrics are printed by FreqDiff and dumped by our runner instead.\ndef _noop(*a, **k):\n    return None\n\n\nset_log_dir = add_hyper = add_hyper_in_file = add_metric = add_best_metric = add_loss = add_other = _noop\nfinish = commit = set_rng_seed = _noop\n"}


FREQDIFF_URL = "https://github.com/AONE-NLP/FreqDiff.git"
FREQDIFF_COMMIT = "0f63433"



def freqdiff_preflight(repo, shims, ds, log):
    """Checks, in seconds and before any training, everything FreqDiff reads from disk for `ds`: the code, the
    extracted splits, the static word graph, and the authors' own loader. Raises with the exact missing path."""
    try:
        os.getcwd()
    except FileNotFoundError:
        raise RuntimeError("the notebook's working folder no longer exists; restart the kernel from the notebook folder")
    need = [os.path.join(repo, "src", f) for f in ("main.py", "utils_entity.py", "knowledge_graph.py", "model.py")]
    d = _prepare_data(repo, ds, log)
    need += [os.path.join(d, f) for f in ("train.txt", "valid.txt", "test.txt", "entity2id.txt", "relation2id.txt",
                                          "stat.txt", "e-w-graph.txt")]
    miss = [p for p in need if not os.path.isfile(p) or os.path.getsize(p) == 0]
    if miss:
        raise RuntimeError(f"FreqDiff preflight for {ds}: missing or empty files: {miss}")
    src = os.path.join(repo, "src")
    for p in (shims, src):
        if p not in sys.path:
            sys.path.insert(0, p)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        import utils_entity, knowledge_graph
        data = utils_entity.load_data(ds)
        ew = knowledge_graph._read_triplets_as_list(os.path.join(d, "e-w-graph.txt"), load_time=False)
    finally:
        os.chdir(cwd)
    log(f"    preflight {ds}: OK ({data.num_nodes} entities, {data.num_rels} relations, {len(data.train)} train facts, "
        f"{len(ew)} entity-word links)")


def fetch_freqdiff(root, log):
    """Clone the authors' FreqDiff repository at a pinned commit (code and all four datasets ship with it)."""
    repo = os.path.join(root, "FreqDiff")
    _ok = os.path.exists(os.path.join(repo, "src", "main.py")) and all(
        os.path.exists(os.path.join(repo, "data", f"{k}.zip")) or os.path.exists(os.path.join(repo, "data", k, "train.txt"))
        for k in ("ICEWS14", "ICEWS18", "ICEWS05-15"))
    if not _ok:   # absent, or an earlier copy lost files: take a clean clone at the pinned commit
        shutil.rmtree(repo, ignore_errors=True)
        tmp = repo + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", FREQDIFF_URL, tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "-q", FREQDIFF_COMMIT], check=True)
        os.replace(tmp, repo)
    log(f"FreqDiff code at {repo} (commit {FREQDIFF_COMMIT})")
    return repo


def write_shims(root):
    """Plain-PyTorch stand-ins for the three packages FreqDiff imports but whose features it barely uses."""
    for rel, src in FD_SHIMS.items():
        p = os.path.join(root, "shims", rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(src)
    return os.path.join(root, "shims")


# ---- exact resume for the authors' training loop -------------------------------------------------------------------
# Their run_experiment is one long function, so the loop is patched by text (each patch must match exactly once):
# a save after every optimiser step (when due) and after every epoch, with model, optimiser, scheduler, epoch order,
# position in the epoch, best scores, patience counter and every random state; and a restore at the start.
_FD_PATCHES = [
    ("        for epoch in range(args.n_epochs):\n",
     "        _start = _FD_RESUME.restore(locals(), model_state_file)\n"
     "        if _start is not None:\n"
     "            best_val_mrr, best_test_mrr, best_epoch, accumulated = _FD_RESUME.best_vars()\n"
     "            epoch = _FD_RESUME.st['epoch']   # defined even when no epoch is left to train (final test uses it)\n"
     "        for epoch in range(_start or 0, args.n_epochs):\n"),
    ("            random.shuffle(idx)  # shuffle based on time\n",
     "            random.shuffle(idx)  # shuffle based on time\n"
     "            idx, _skip, epoch_losses = _FD_RESUME.mid_epoch(epoch, idx, epoch_losses)\n"),
    ("                if train_sample_num == 0: continue  # make sure at least one history graph\n",
     "                if batch_idx < _skip: continue\n"
     "                if train_sample_num == 0: continue  # make sure at least one history graph\n"),
    ("                    optimizer.zero_grad()  # 重置梯度\n",
     "                    optimizer.zero_grad()  # 重置梯度\n"
     "                    _FD_RESUME.maybe_save(locals(), batch_idx + 1)\n"),
    ("                        print(\"Max epoch reached! Training done.\")\n",
     "                        print(\"Max epoch reached! Training done.\")\n"
     "                        _FD_RESUME.end_epoch(locals(), model_state_file, stopped=True)\n"),
    ("                    if accumulated >= args.patience:\n",
     "                    if accumulated >= args.patience:\n"
     "                        _FD_RESUME.end_epoch(locals(), model_state_file, stopped=True)\n"),
    ("\n        print('--- test best epoch model at epoch {}'.format(best_epoch))\n",
     "                _FD_RESUME.end_epoch(locals(), model_state_file)\n"
     "\n        print('--- test best epoch model at epoch {}'.format(best_epoch))\n"),
]


class FDResume:
    """Checkpoints of FreqDiff training in the bucket (through a PhaseCkpt): 'fd_state' (everything needed to continue
    exactly) and 'fd_best' (the authors' best-validation checkpoint, which their final test reloads)."""

    def __init__(self, ck, log, every_min=10, label="FreqDiff"):
        self.ck, self.log, self.every, self.t_last, self.st = ck, log, every_min * 60, time.time(), None
        self.label = label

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

    def _state(self, L, mid, pos=0, stopped=False):
        return dict(model={k: v.detach().cpu() for k, v in L["model"].state_dict().items()},
                    opt=L["optimizer"].state_dict(), sched=L["scheduler"].state_dict(), epoch=L["epoch"], mid=mid,
                    pos=pos, idx=list(L["idx"]) if mid else None, epoch_losses=list(L["epoch_losses"] if "epoch_losses" in L else L["losses"]) if mid else None,
                    best=(L["best_val_mrr"], L["best_test_mrr"], L["best_epoch"], L["accumulated"]),
                    stopped=stopped, rng=self._rng())

    def restore(self, L, best_file):
        if self.ck is None:
            return None
        st = self.ck.load("fd_state")
        if st is None:
            return None
        b = self.ck.load("fd_best")
        if b is not None:
            import torch
            os.makedirs(os.path.dirname(best_file), exist_ok=True)
            torch.save(b, best_file)
        L["model"].load_state_dict(st["model"])
        L["optimizer"].load_state_dict(st["opt"])
        L["scheduler"].load_state_dict(st["sched"])
        self.st = st
        if st["stopped"]:
            self.log(f"    {self.label}: training had finished (early stop at epoch {st['epoch']}); going to the final test")
            return 10 ** 9
        if st["mid"]:
            self.log(f"    {self.label}: resumed inside epoch {st['epoch']} at step {st['pos']}")
            return st["epoch"]
        self._set_rng(st["rng"])
        self.log(f"    {self.label}: resumed after epoch {st['epoch']}")
        return st["epoch"] + 1

    def put_best(self, best_file):
        """Test-only run (the authors' --test path): write the trained best-validation checkpoint where their code
        loads it from. Raises if this (dataset, seed) has not been trained."""
        import torch
        b = None if self.ck is None else self.ck.load("fd_best")
        if b is None:
            raise RuntimeError(f"{self.label}: no trained best checkpoint in the bucket for this run; train it first")
        os.makedirs(os.path.dirname(best_file) or ".", exist_ok=True)
        torch.save(b, best_file)
        self.log(f"    {self.label}: best checkpoint (epoch {b.get('epoch')}) restored for the test-only run")

    def best_vars(self):
        return self.st["best"]

    def mid_epoch(self, epoch, idx, epoch_losses):
        st = self.st
        _n = int(os.environ.get("EV_SMOKE_STEPS", "0"))   # offline test hook only (a short epoch); never set on molab
        if st is not None and st["mid"] and st["epoch"] == epoch:
            self.st = dict(st, mid=False)
            self._set_rng(st["rng"])
            return (st["idx"][:_n] if _n else st["idx"]), st["pos"], st["epoch_losses"]
        return (idx[:_n] if _n else idx), 0, epoch_losses

    def maybe_save(self, L, pos):
        if self.ck is None or time.time() - self.t_last < self.every:
            return
        self.ck.save("fd_state", self._state(L, True, pos))
        self.t_last = time.time()

    def end_epoch(self, L, best_file, stopped=False):
        if self.ck is None:
            return
        import torch
        if L["best_epoch"] == L["epoch"] and os.path.exists(best_file):
            self.ck.save("fd_best", torch.load(best_file, map_location="cpu"))
        self.ck.save("fd_state", self._state(L, False, stopped=stopped))
        self.t_last = time.time()
        self.log(f"    {self.label} epoch {L['epoch']}: best valid MRR {float(L['best_val_mrr']):.4f} at epoch {L['best_epoch']}"
                 + (" (stopped)" if stopped else ""))


def _load_patched_main(src, resume, main_file="main.py", patches=None):
    import types as _t
    text = open(os.path.join(src, main_file), encoding="utf-8").read()
    for a, b in (_FD_PATCHES if patches is None else patches):
        n = text.count(a)
        if n != 1:
            raise RuntimeError(f"{main_file}: patch site found {n} times (expected 1): {a.strip()[:60]!r}")
        text = text.replace(a, b)
    mod = _t.ModuleType("main")
    mod.__file__ = os.path.join(src, main_file)
    mod._FD_RESUME = resume
    sys.modules["main"] = mod
    exec(compile(text, mod.__file__, "exec"), mod.__dict__)
    return mod


def run_freqdiff(repo, shims, ds, epochs, log, ck=None, extra_argv=(), topk=500, device_gpu=0, every_min=10):
    """Train FreqDiff with the authors' defaults (best epoch chosen on valid, early stopping), resumable, and return
    the per-question dumps {split: dict(t, spo, ix, sc, true_sc, frank, rank)} of the best checkpoint."""
    _prepare_data(repo, ds, log)
    src = os.path.join(repo, "src")
    for p in (shims, src):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("TQDM_DISABLE", "1")
    import torch
    if not torch.cuda.is_available():   # the authors' code calls .cuda() and .to(args.gpu) unconditionally
        torch.Tensor.cuda = lambda self, *a, **k: self
        _to = torch.Tensor.to

        def _to_cpu(self, *a, **k):
            if a and isinstance(a[0], int):
                a = ("cpu",) + a[1:]
            return _to(self, *a, **k)
        torch.Tensor.to = _to_cpu
        device_gpu = -1
    resume = FDResume(ck, log, every_min)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        M = _load_patched_main(src, resume)
        text = open(os.path.join(src, "main.py"), encoding="utf-8").read()
        ptxt = text[text.index("    parser = argparse.ArgumentParser"):text.index("    args = parser.parse_args()")]
        ns = {"argparse": argparse}
        exec("def _mk():\n" + ptxt + "    return parser\n", ns)
        args = ns["_mk"]().parse_args(["--dataset", ds, "--n_epochs", str(epochs), "--gpu", str(device_gpu), *extra_argv])
        return _run_with_hooks(M, args, ds, log, topk)
    finally:
        os.chdir(cwd)


def _run_with_hooks(M, args, ds, log, topk, label="FreqDiff"):
    import torch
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
        if state["valid_kwargs"] is None:   # resumed with no epoch left to train: build the valid call like main.py does
            state["valid_kwargs"] = dict(kw, query_times=vtimes, test_list=vl,
                                         all_ans_list=M.utils_entity.load_all_answers_for_time_filter(
                                             data.valid, nr, data.num_nodes))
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
    M.run_experiment(args)
    out = {}
    for name, chunks in dumps.items():
        out[name] = dict(t=np.concatenate([np.full(len(c["spo"]), c["t"]) for c in chunks]),
                         spo=np.concatenate([c["spo"] for c in chunks]), ix=np.concatenate([c["ix"] for c in chunks]),
                         sc=np.concatenate([c["sc"] for c in chunks]), true_sc=np.concatenate([c["true_sc"] for c in chunks]),
                         frank=np.concatenate([c["frank"] for c in chunks]), rank=np.concatenate([c["rank"] for c in chunks]))
        log(f"    {label} {ds} {name}: filtered MRR {np.mean(1.0 / out[name]['frank']):.4f} on {len(out[name]['frank'])} questions")
    log(f"    {label} {ds}: done in {(time.time() - t0) / 60:.1f} min (this session)")
    return out


# ======================================================================================================
# EXPERT ARBITER: our closure learner and FreqDiff as experts, arbitrated per question (fitted on VALID)
# ======================================================================================================
# Candidates per question: the closure learner's candidates  ∪  FreqDiff's top-K. Features: each expert's score, rank
# and presence, and the query-time cells FreqDiff lacks (#64): gap from the subject's last event to the query time,
# whether the candidate is inside FreqDiff's 64-event window, ever in the subject's history, days since the pair last
# met. FreqDiff's score of the TRUE object is never read (only its top-500 list), so no label leaks. Neither expert
# trained on valid, so fitting the arbiter on valid and testing on test is clean.
BLEND_FEATURES = ["our_s", "our_in", "our_rk", "fd_s", "fd_in", "fd_rk", "fd_gap1", "log_gap_q", "in_win64", "in_hist",
                  "log_dt_pair", "hist_len", "our_top_margin", "fd_top_margin"]
BLEND_ARMS = {"blend": list(range(14)), "blend_scores_only": [0, 1, 2, 3, 4, 5, 6, 12, 13],
              "freqdiff_plus_query_time_cells": [3, 4, 5, 6, 7, 8, 9, 10, 11, 13]}


def _names_file(p):
    norm = lambda x: (x[1:-1] if len(x) > 1 and x[0] == x[-1] == '"' else x).replace('""', '"')
    d = {}
    for line in open(p, encoding="utf-8"):
        a = line.rstrip("\r\n").split("\t")
        if len(a) >= 2:
            d[int(a[1])] = norm(a[0])
    return d


def freqdiff_id_maps(fd_dir, rg_dir):
    """FreqDiff numbers entities and relations differently from the RE-GCN release; the facts are identical (checked
    for ICEWS14/18/05-15 and GDELT), so map by name. Two ICEWS14 names differ only by CSV quoting."""
    fe, fr = _names_file(os.path.join(fd_dir, "entity2id.txt")), _names_file(os.path.join(fd_dir, "relation2id.txt"))
    re_, rr_ = _names_file(os.path.join(rg_dir, "entity2id.txt")), _names_file(os.path.join(rg_dir, "relation2id.txt"))
    ie, ir = {v: k for k, v in re_.items()}, {v: k for k, v in rr_.items()}
    if len(ie) != len(re_) or len(ie) != len(fe):
        raise RuntimeError("entity names are not unique or the two releases differ; the name join is not safe")
    e_map = np.array([ie[fe[i]] for i in range(len(fe))], np.int64)
    r_map = np.array([ir[fr[i]] for i in range(len(fr))], np.int64)
    raw_t = np.unique(np.concatenate([np.loadtxt(os.path.join(rg_dir, f"{k}.txt"), dtype=np.int64, usecols=3, ndmin=1)
                                      for k in ("train", "valid", "test")]))
    tix = {int(t): i for i, t in enumerate(raw_t)}       # load_dataset re-indexes time stamps; FreqDiff keeps raw ones
    return e_map, r_map, len(rr_), tix


def _fd_index(F, e_map, r_map, NR, tix):
    idx = defaultdict(list)
    for i, ((s, r, o), t) in enumerate(zip(F["spo"], F["t"])):
        r2 = int(r_map[int(r) % NR]) + (NR if int(r) >= NR else 0)
        idx[(int(e_map[s]), r2, int(e_map[o]), tix[int(t)])].append(i)
    return idx


def _blend_rows(M, s, r, o, t, sel, osc, F, i, e_map, kfd):
    NE = M.NE
    fix, fsc = e_map[F["ix"][i][:kfd]], F["sc"][i][:kfd]
    filt = M.truth[(s, r, t)] - {o}
    keep = np.fromiter((int(c) not in filt for c in fix), bool, len(fix))
    fix, fsc = fix[keep], fsc[keep]
    cand = np.unique(np.concatenate([sel, fix]))
    pos = {int(c): j for j, c in enumerate(cand)}
    X = np.zeros((len(cand), len(BLEND_FEATURES)), np.float32)
    oj = np.array([pos[int(c)] for c in sel], int)
    X[:, 0] = (osc.min() if len(osc) else 0) - 1; X[oj, 0] = osc; X[oj, 1] = 1
    ork = np.empty(len(osc)); ork[np.argsort(-osc)] = np.arange(1, len(osc) + 1)
    X[:, 2] = np.log1p(1000); X[oj, 2] = np.log1p(ork)
    fj = np.array([pos[int(c)] for c in fix], int)
    X[:, 3] = (fsc.min() if len(fsc) else 0) - 1
    if len(fj):
        X[fj, 3] = fsc; X[fj, 4] = 1; X[fj, 5] = np.log1p(np.arange(1, len(fj) + 1))
    X[:, 5] = np.where(X[:, 4] == 1, X[:, 5], np.log1p(1000))
    X[:, 6] = (fsc[0] - X[:, 3]) if len(fsc) else 0
    h = M.A[M.starts[s]:M.starts[s + 1]]
    h = h[:np.searchsorted(h[:, 3], t)]
    X[:, 7] = np.log1p(t - h[-1, 3]) if len(h) else np.log1p(1e4)
    if len(h):
        X[:, 8] = np.isin(cand, h[-64:, 2]); X[:, 9] = np.isin(cand, h[:, 2])
        last = np.full(NE, 1e4); np.minimum.at(last, h[:, 2], t - h[:, 3]); X[:, 10] = np.log1p(last[cand])
    else:
        X[:, 10] = np.log1p(1e4)
    X[:, 11] = np.log1p(len(h))
    so = np.sort(osc)
    X[:, 12] = (so[-1] - so[-2]) if len(so) > 1 else 0
    X[:, 13] = (fsc[0] - fsc[1]) if len(fsc) > 1 else 0
    return X, (cand == o).astype(np.int8)


def _rr(sc, y):
    if not y.any():
        return 0.0
    v = sc[y == 1][0]
    return 1.0 / (1 + (sc > v).sum() + 0.5 * ((sc == v).sum() - 1))


def expert_arbiter(D, cands, fd_dumps, fd_dir, rg_dir, log, kfd=50, max_fit_questions=60000, seed=0, trees=300):
    """Fit the expert arbiter on valid, score test. Returns (summary, per-question arrays)."""
    import lightgbm as lgb
    M = EventCells(D)
    e_map, r_map, NR, tix = freqdiff_id_maps(fd_dir, rg_dir)
    rng = np.random.default_rng(seed)
    res = {}
    # ---- fit on (a sample of) valid
    Fv = fd_dumps["valid"]
    iv = _fd_index(Fv, e_map, r_map, NR, tix)
    Cv = cands["valid_cand"]
    pick = np.sort(rng.choice(len(Cv), min(max_fit_questions, len(Cv)), replace=False))
    XS, YS, GS = [], [], []
    for q in pick:
        s, r, o, t, sel = Cv[q]
        i = iv[(s, r, o, t)][0]
        X, y = _blend_rows(M, s, r, o, t, sel, cands["valid_cand_score"][q], Fv, i, e_map, kfd)
        XS.append(X); YS.append(y); GS.append(len(y))
    X, Y = np.vstack(XS), np.concatenate(YS)
    del XS, YS
    models = {}
    for arm, cols in BLEND_ARMS.items():
        models[arm] = lgb.LGBMRanker(objective="lambdarank", n_estimators=trees, learning_rate=0.05, num_leaves=31,
                                     min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                                     random_state=seed, verbose=-1, deterministic=True, force_row_wise=True
                                     ).fit(X[:, cols], Y, group=GS)
    log(f"    expert arbiter fitted on {len(GS)} valid questions ({len(Y)} rows)")
    del X, Y
    # ---- score test, streaming (no big matrix kept)
    Ft = fd_dumps["test"]
    it = _fd_index(Ft, e_map, r_map, NR, tix)
    rr = {a: [] for a in models}
    ours, fd, keys, recall = [], [], [], []
    for q, (s, r, o, t, sel) in enumerate(cands["test_cand"]):
        i = it[(s, r, o, t)].pop(0)
        osc = cands["test_cand_score"][q]
        X, y = _blend_rows(M, s, r, o, t, sel, osc, Ft, i, e_map, kfd)
        for arm, m in models.items():
            rr[arm].append(_rr(m.predict(X[:, BLEND_ARMS[arm]]), y))
        ours.append(_rr(osc, (sel == o).astype(np.int8)))
        fd.append(1.0 / Ft["frank"][i]); keys.append((s, r, o, t)); recall.append(bool(y.any()))
    ours, fd = np.array(ours), np.array(fd)
    arr = {a: np.array(v, np.float32) for a, v in rr.items()}
    arr.update(ours=ours.astype(np.float32), freqdiff=fd.astype(np.float32), keys=np.array(keys, np.int64))
    # ---- slices from the theory (#64)
    sl = {}
    for j, (s, r, o, t) in enumerate(keys):
        h = M.A[M.starts[s]:M.starts[s + 1]]; h = h[:np.searchsorted(h[:, 3], t)]
        if not len(h):
            k = "no_history"
        elif not (h[:, 2] == o).any():
            k = "new_pair"
        elif not (h[-64:, 2] == o).any():
            k = "outside_freqdiff_window"
        else:
            k = "inside_freqdiff_window"
        sl.setdefault(k, []).append(j)
        sl.setdefault("stale_input" if len(h) and h[-1, 3] < t - 1 else "fresh_input", []).append(j)
    summary = dict(n_test=len(keys), union_candidate_recall=float(np.mean(recall)), kfd=kfd, fit_questions=int(len(GS)),
                   test={a: float(v.mean()) for a, v in arr.items() if a != "keys"},
                   oracle=float(np.maximum(ours, fd).mean()),
                   slices={k: dict(share=len(v) / len(keys), ours=float(ours[v].mean()), freqdiff=float(fd[v].mean()),
                                   blend=float(arr["blend"][v].mean())) for k, v in sl.items()})
    return summary, arr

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


# ---------------------------------------------------------------------------------------------------- NADEx as a cell
# Runs the official NADEx code (EACL 2026, github.com/AONE-NLP/TKG-NADEx) with the same three adapters as FreqDiff
# (plain-PyTorch DGL / torch_scatter / fitlog stand-ins, the two per-time history inputs computed in memory with the
# exact semantics of the authors' tri2seq.py and unseen_event.py, exact resume), plus the fixes the release needs before
# it can run at all. Every fix is a literal text replacement that must match exactly once; each is listed in
# NADEX_PORT_FIXES with the reason, and none changes the model, the training or the evaluation.
# Protocol (the authors' README): train with default flags (best epoch chosen on valid MRR, patience 20), then test the
# best checkpoint with the per-dataset flags the README gives. Both results are reported.
NADEX_URL = "https://github.com/AONE-NLP/TKG-NADEx.git"
NADEX_COMMIT = "0b1902007692387d5295230a88bba9f32ad378e7"
NADEX_NAME = {"ICEWS14": "ICEWS14", "ICEWS18": "ICEWS18", "ICEWS05-15": "ICEWS05_15", "GDELT": "GDELT"}
NADEX_ZIP = {"ICEWS14": "ICEWS14", "ICEWS18": "ICEWS18", "ICEWS05_15": "ICEWS05-15", "GDELT": "GDELT"}
# README test commands (the ICEWS05-15 one says "--dataset ICEWS14", a typo; its flags are used with ICEWS05_15)
NADEX_TEST_FLAGS = {
    "ICEWS14": ["--pattern_noise_radio", "2.0", "--seen_addition", "--refinements_radio", "1.5"],
    "ICEWS18": ["--refinements_radio", "2.0", "--seen_addition", "--pattern_noise_radio", "2.0"],
    "ICEWS05_15": ["--refinements_radio", "2.0", "--seen_addition", "--pattern_noise_radio", "0.5"],
    "GDELT": ["--refinements_radio", "2.0", "--seen_addition", "--pattern_noise_radio", "2.5"],
}
NADEX_PORT_FIXES = [   # (file, old, new, why)
    ("main_NADEx.py", "from src import utils_entity\n", "import utils_entity\n",
     "imports a package 'src' that does not exist as one; the module sits next to main_NADEx.py"),
    ("main_NADEx.py", "from model_dreamrec import create_model_diffu, Att_Diffuse_model\n",
     "from model_NADEx import create_model_diffu, Att_Diffuse_model\n",
     "module model_dreamrec is not in the release (ImportError); the model is in model_NADEx.py"),
    ("model_NADEx.py", "from difffu_dreamrec import DiffuRec\n", "from difffu_NADEx import DiffuRec\n",
     "module difffu_dreamrec is not in the release (ImportError); the diffusion code is in difffu_NADEx.py"),
    ("main_NADEx.py", '"/mnt/sdb/user_data/gyl/DiffuTKG/data/" + args.dataset + "/e-w-graph.txt"',
     '"./data/" + args.dataset + "/e-w-graph.txt"', "absolute path on the authors' machine"),
    ("utils_entity.py", 'knwlgrh.load_from_local("F:\\code\\TKG\\DiffuTKG-main\\data", dataset)',
     'knwlgrh.load_from_local("./data", dataset)', "Windows path on the authors' machine"),
]


def fetch_nadex(root, log):
    """Clone the authors' NADEx repository at the pinned commit and apply the port fixes (each must match once)."""
    repo = os.path.join(root, "TKG-NADEx")
    if not os.path.exists(os.path.join(repo, ".nadex_port_ok")):
        shutil.rmtree(repo, ignore_errors=True)
        tmp = repo + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", NADEX_URL, tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "-q", NADEX_COMMIT], check=True)
        apply_nadex_fixes(tmp, log)
        with open(os.path.join(tmp, ".nadex_port_ok"), "w") as fh:
            fh.write(NADEX_COMMIT + "\n")
        os.replace(tmp, repo)
    log(f"NADEx code at {repo} (commit {NADEX_COMMIT[:7]}, {len(NADEX_PORT_FIXES)} port fixes applied)")
    return repo


def apply_nadex_fixes(repo, log):
    for f, a, b, why in NADEX_PORT_FIXES:
        p = os.path.join(repo, "src", f)
        text = open(p, encoding="utf-8").read()
        n = text.count(a)
        if n != 1:
            raise RuntimeError(f"NADEx port fix site in {f} found {n} times (expected 1): {a.strip()[:70]!r}")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text.replace(a, b))
        log(f"    NADEx fix in {f}: {why}")


def _prepare_nadex_data(repo, dsn, log):
    d = os.path.join(repo, "data", dsn)
    need = ("train.txt", "valid.txt", "test.txt", "entity2id.txt", "relation2id.txt", "stat.txt")
    missing = [f for f in need if not os.path.exists(os.path.join(d, f))]
    if missing:
        import zipfile
        zp = os.path.join(repo, "data", f"{NADEX_ZIP[dsn]}.zip")
        if not os.path.exists(zp):
            raise FileNotFoundError(f"NADEx archive {zp} is missing (needed because {d} lacks {missing})")
        with zipfile.ZipFile(zp) as z:
            z.extractall(d)
        log(f"    extracted {NADEX_ZIP[dsn]}.zip into data/{dsn} (the code only accepts the name {dsn})")
    if not os.path.exists(os.path.join(d, "e-w-graph.txt")) and os.path.exists(os.path.join(d, "ent2word.py")):
        import runpy, contextlib, io as _io   # ICEWS05-15 ships ent2word.py but not its output
        cwd = os.getcwd()
        try:
            os.chdir(d)
            with contextlib.redirect_stdout(_io.StringIO()):
                runpy.run_path(os.path.join(d, "ent2word.py"), run_name="__main__")
        finally:
            os.chdir(cwd)
        log(f"    built e-w-graph.txt for {dsn} with the authors' ent2word.py")
    sp_ = os.path.join(d, "stat.txt")
    with open(sp_) as fh:
        f = fh.readline().strip().split("\t")
    if len(f) != 2:
        with open(sp_, "w") as fh:
            fh.write(f"{f[0]}\t{f[1]}\n")
        log(f"    {dsn}: stat.txt trimmed to 'entities<TAB>relations' (it had {len(f)} fields)")
    return d


def nadex_preflight(repo, shims, ds, log):
    """Checks, before any training, every file NADEx reads for `ds` and that its code imports and loads the data."""
    dsn = NADEX_NAME[ds]
    src = os.path.join(repo, "src")
    need = [os.path.join(src, f) for f in ("main_NADEx.py", "model_NADEx.py", "difffu_NADEx.py", "utils_entity.py",
                                           "knowledge_graph.py", "regcn.py", "step_sample.py")]
    d = _prepare_nadex_data(repo, dsn, log)
    need += [os.path.join(d, f) for f in ("train.txt", "valid.txt", "test.txt", "entity2id.txt", "relation2id.txt",
                                          "stat.txt", "e-w-graph.txt")]
    miss = [p for p in need if not os.path.isfile(p) or os.path.getsize(p) == 0]
    if miss:
        raise RuntimeError(f"NADEx preflight for {ds}: missing or empty files: {miss}")
    for p in (shims, src):
        if p not in sys.path:
            sys.path.insert(0, p)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        import utils_entity, knowledge_graph, model_NADEx, difffu_NADEx   # noqa: F401  (import errors surface here)
        data = utils_entity.load_data(dsn)
        ew = knowledge_graph._read_triplets_as_list(os.path.join(d, "e-w-graph.txt"), load_time=False)
        M = _load_patched_main(src, FDResume(None, log, label="NADEx"), "main_NADEx.py", NADEX_PATCHES)
        _nadex_args(src, dsn, 1, -1, 0, ())
    finally:
        os.chdir(cwd)
    log(f"    preflight NADEx {ds}: OK ({data.num_nodes} entities, {data.num_rels} relations, {len(data.train)} train "
        f"facts, {len(ew)} entity-word links, patched main loads)")
    return M is not None


# The FreqDiff resume patches, adapted to NADEx's loop (its per-epoch loss list is called `losses`), plus one patch on
# the authors' --test path that puts the trained best checkpoint where their code reads it.
NADEX_PATCHES = [(a, b.replace("idx, _skip, epoch_losses = _FD_RESUME.mid_epoch(epoch, idx, epoch_losses)",
                               "idx, _skip, losses = _FD_RESUME.mid_epoch(epoch, idx, losses)"))
                 for a, b in _FD_PATCHES] + [
    ("    if args.test:\n", "    if args.test:\n        _FD_RESUME.put_best(model_state_file)\n")]


def _nadex_args(src, dsn, epochs, gpu, seed, extra):
    text = open(os.path.join(src, "main_NADEx.py"), encoding="utf-8").read()
    ptxt = text[text.index("    parser = argparse.ArgumentParser"):text.index("    args = parser.parse_args()")]
    ns = {"argparse": argparse}
    exec("def _mk():\n" + ptxt + "    return parser\n", ns)
    return ns["_mk"]().parse_args(["--dataset", dsn, "--n_epochs", str(epochs), "--gpu", str(gpu), "--seed", str(seed),
                                   *extra])


def run_nadex(repo, shims, ds, epochs, seed, log, ck=None, test_only=False, topk=10, device_gpu=0, every_min=10,
              test_flags=None):
    """test_only=False: train with the authors' defaults (resumable) and test the best checkpoint with default flags.
    test_only=True: the authors' --test run of the trained best checkpoint with the README's flags for `ds`.
    Returns {split: dict(t, spo, ix, sc, true_sc, frank, rank)} for valid and test."""
    dsn = NADEX_NAME[ds]
    _prepare_nadex_data(repo, dsn, log)
    src = os.path.join(repo, "src")
    for p in (shims, src):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("TQDM_DISABLE", "1")
    import torch
    if not torch.cuda.is_available():   # the authors' code calls .cuda() and .to(args.gpu) unconditionally
        torch.Tensor.cuda = lambda self, *a, **k: self
        _to = torch.Tensor.to

        def _to_cpu(self, *a, **k):
            if a and isinstance(a[0], int):
                a = ("cpu",) + a[1:]
            return _to(self, *a, **k)
        torch.Tensor.to = _to_cpu
        device_gpu = -1
    resume = FDResume(ck, log, every_min, label="NADEx")
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        M = _load_patched_main(src, resume, "main_NADEx.py", NADEX_PATCHES)
        flags = NADEX_TEST_FLAGS[dsn] if test_flags is None else list(test_flags)
        extra = (["--test"] + flags) if test_only else []
        args = _nadex_args(src, dsn, epochs, device_gpu, seed, extra)
        return _run_with_hooks(M, args, dsn, log, topk, label="NADEx" + ((" (README test flags)" if test_flags is None else f" (test flags {flags})") if test_only else ""))
    finally:
        os.chdir(cwd)


# ------------------------------------------------------------------------------------------- witness levels (#78)
# Witness level of a test question (s, r, o, t), from the history strictly before t:
#   3 the triple (s, r, o) was seen | 2 the pair (s, o) was seen with another relation | 1 o is two hops from s
#   0 o was seen but is farther | -1 o was never seen before t
WITNESS_LEVELS = [(3, "W3 same triple seen"), (2, "W2 pair seen, other relation"), (1, "W1 two hops"),
                  (0, "W0 farther"), (-1, "Wn entity never seen")]


def witness_levels(M, Q, log, batch=2000):
    import scipy.sparse as _sp
    lev = np.full(len(Q), -9, np.int8)
    times = np.unique(Q[:, 3])
    t0 = time.time()
    for j, t in enumerate(times):
        E = M.C[:M.tst[t]]
        A = _sp.csr_matrix((np.ones(len(E), np.float32), (E[:, 0], E[:, 2])), shape=(M.NE, M.NE))
        A.sum_duplicates(); A.data[:] = 1
        seen = np.zeros(M.NE, bool); seen[E[:, 0]] = True; seen[E[:, 2]] = True
        idx = np.where(Q[:, 3] == t)[0]
        for b in range(0, len(idx), batch):
            ii = idx[b:b + batch]
            R = A[Q[ii, 0]] @ A
            two = np.asarray(R[np.arange(len(ii)), Q[ii, 2]]).ravel() > 0
            for k, i in enumerate(ii):
                s, r, o = int(Q[i, 0]), int(Q[i, 1]), int(Q[i, 2])
                h = M.A[M.starts[s]:M.starts[s + 1]]
                h = h[:np.searchsorted(h[:, 3], t)]
                m = h[:, 2] == o
                lev[i] = 3 if (h[m, 1] == r).any() else 2 if m.any() else 1 if two[k] else 0 if seen[o] else -1
        if (j + 1) % 50 == 0:
            log(f"    witness levels: {j + 1}/{len(times)} time steps ({(time.time() - t0) / 60:.1f} min)")
    assert (lev != -9).all()
    return lev


# ------------------------------------------------------------------------------- seed ensemble + newcomer layer (#84)
# Seed ensemble. Each seed's closure learner dumps, for every valid/test question, its candidate entities (the filtered
# entities already removed) and the ranker's score for each. The ensemble ranks the union of the seeds' candidates by a
# combination of per-seed scores. Two combinations are computed; the one with the higher VALID MRR is reported on test:
#   "z": mean over seeds of the per-question z-score (a candidate a seed did not propose gets that seed's minimum - 1);
#   "rank": mean over seeds of -log(rank within the seed's list) (a missing candidate gets rank = list length + 1).
# Newcomer layer. Entities never seen before t (first appearance >= t) are almost never proposed (recall 0.7% on
# ICEWS14), so newcomer answers score 0. The layer appends every unfiltered newcomer with score a + b * [same name group
# as the subject], in the units of the combined score. (a, b) is chosen on VALID MRR from a grid that includes
# a = -inf (layer off), so the layer is used only if validation says it helps.
import time
import numpy as np


def first_seen(D):
    fs = np.full(D["NE"], np.iinfo(np.int64).max, np.int64)
    for a in D["splits"].values():
        np.minimum.at(fs, a[:, 0], a[:, 3]); np.minimum.at(fs, a[:, 2], a[:, 3])
    return fs


def truth_sets(D):
    from collections import defaultdict
    tr = defaultdict(set)
    NR = D["NR"]
    for a in D["splits"].values():
        for s, r, o, t in a:
            tr[(int(s), int(r), int(t))].add(int(o)); tr[(int(o), int(r) + NR, int(t))].add(int(s))
    return tr


def _combine(lists, how):
    """lists: per seed, (cand int32 array, score float32 array) for one question -> (union, combined score)."""
    U = np.unique(np.concatenate([c for c, _ in lists]))
    tot = np.zeros(len(U), np.float64)
    for c, sc in lists:
        pos = np.searchsorted(U, c)
        if how == "z":
            z = (sc - sc.mean()) / (sc.std() + 1e-9)
            v = np.full(len(U), z.min() - 1.0 if len(z) else 0.0)
            v[pos] = z
        else:
            rk = np.empty(len(sc)); rk[np.argsort(-sc, kind="stable")] = np.arange(1, len(sc) + 1)
            v = np.full(len(U), -np.log(len(sc) + 1.0))
            v[pos] = -np.log(rk)
        tot += v
    return U, tot / len(lists)


def _rr_set(U, sc, o, extra_scores=None, extra_ids=None):
    """Reciprocal rank of o (ties count half). extra = newcomers not in U (unfiltered), with their scores."""
    j = np.searchsorted(U, o)
    if j < len(U) and U[j] == o:
        so = sc[j]
    elif extra_ids is not None and len(extra_ids):
        k = np.where(extra_ids == o)[0]
        if not len(k):
            return 0.0
        so = extra_scores[k[0]]
    else:
        return 0.0
    gt = (sc > so).sum(); eq = (sc == so).sum()
    if extra_scores is not None and len(extra_scores):
        gt += (extra_scores > so).sum(); eq += (extra_scores == so).sum()
    return 1.0 / (1 + gt + (eq - 1) / 2)


def seed_ensemble(D, dumps, grp, log, a_grid=(-6, -5, -4, -3, -2.5, -2, -1.5, -1, -0.5),
                  b_grid=(0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0)):
    """dumps: list over seeds of {valid_cand, valid_cand_score, test_cand, test_cand_score} (same question order).
    Returns summary dict and per-question arrays."""
    t0 = time.time()
    fs = first_seen(D)
    order = np.argsort(fs, kind="stable"); fs_sorted = fs[order]
    truth = truth_sets(D)
    out, arrays = {}, {}
    for split in ("valid", "test"):
        Q = [q[:4] for q in dumps[0][f"{split}_cand"]]
        for d in dumps[1:]:
            if [q[:4] for q in d[f"{split}_cand"]] != Q:
                raise ValueError(f"{split}: the seeds' dumps list different questions or a different order")
        n = len(Q)
        rr = {f"seed{i}": np.zeros(n, np.float32) for i in range(len(dumps))}
        for how in ("z", "rank"):
            rr[how] = np.zeros(n, np.float32)
        comb = {"z": [], "rank": []}
        newc = []
        for i, (s, r, o, t) in enumerate(Q):
            lists = [(d[f"{split}_cand"][i][4], d[f"{split}_cand_score"][i]) for d in dumps]
            for k, (c, sc) in enumerate(lists):
                ordc = np.argsort(c); rr[f"seed{k}"][i] = _rr_set(c[ordc], sc[ordc], o)
            for how in ("z", "rank"):
                U, sc = _combine(lists, how)
                rr[how][i] = _rr_set(U, sc, o)
                comb[how].append((U, sc.astype(np.float32)))
            # newcomers at t: first appearance >= t, not filtered, not already a candidate (union is the same for both)
            N = order[np.searchsorted(fs_sorted, t):]
            filt = truth[(s, r, t)] - {o}
            if filt:
                N = N[~np.isin(N, np.fromiter(filt, np.int64, len(filt)))]
            N = N[~np.isin(N, comb["z"][-1][0])]
            newc.append((N.astype(np.int32), (grp[N] == grp[s]).astype(np.int8)))
        res = {k: float(v.mean()) for k, v in rr.items()}
        out[split] = res
        arrays.update({f"{split}_{k}": v for k, v in rr.items()})
        arrays[f"{split}_q"] = np.array(Q, np.int64)
        out[f"_{split}_comb"], out[f"_{split}_newc"] = comb, newc
        log(f"    {split}: " + "  ".join(f"{k} {v:.4f}" for k, v in res.items()) + f"  ({time.time() - t0:.0f}s)")
    best = max(("z", "rank"), key=lambda h: out["valid"][h])
    # newcomer layer: grid on valid, in the units of the chosen combination
    def layer(split, a, b):
        comb, newc, Q = out[f"_{split}_comb"][best], out[f"_{split}_newc"], arrays[f"{split}_q"]
        v = np.zeros(len(Q), np.float32)
        for i in range(len(Q)):
            U, sc = comb[i]; N, m = newc[i]
            v[i] = _rr_set(U, sc, int(Q[i, 2]), (a + b * m).astype(np.float32), N)
        return v
    grid = {}
    for a in a_grid:
        for b in b_grid:
            grid[(a, b)] = float(layer("valid", a, b).mean())
    a_b = max(grid, key=grid.get)
    use = grid[a_b] > out["valid"][best]
    arrays["test_final"] = layer("test", *a_b) if use else arrays[f"test_{best}"]
    arrays["valid_final"] = layer("valid", *a_b) if use else arrays[f"valid_{best}"]
    summ = dict(valid={k: v for k, v in out["valid"].items()}, test={k: v for k, v in out["test"].items()},
                combination=best, newcomer_layer=dict(used=bool(use), a=a_b[0], b=a_b[1], valid_mrr=grid[a_b],
                                                       valid_grid={f"{a},{b}": v for (a, b), v in grid.items()}),
                final=dict(valid=float(arrays["valid_final"].mean()), test=float(arrays["test_final"].mean())),
                n_seeds=len(dumps), seconds=time.time() - t0)
    return summ, arrays


# ------------------------------------------------------------------------------------- isolation of external code
def isolate_external(roots, log=None):
    """Drop modules loaded from any folder in `roots` and remove those folders from sys.path."""
    roots = [os.path.abspath(r) for r in roots if r]
    n = 0
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None) or ""
        if f and any(os.path.abspath(f).startswith(r + os.sep) for r in roots):
            del sys.modules[name]
            n += 1
    if "main" in sys.modules and not getattr(sys.modules["main"], "__file__", None):
        del sys.modules["main"]
    sys.path[:] = [p for p in sys.path if not any(os.path.abspath(p) == r or os.path.abspath(p).startswith(r + os.sep)
                                                 for r in roots)]
    if log:
        log(f"    isolation: {n} modules of other code bases dropped")
    return n
'''
    AU_SRC = r'''"""Best-of-K audit of the released FreqDiff and NADEx evaluation (run log #128).

The released utils_entity.py of FreqDiff (commit 0f63433), NADEx (0b19020) and DiffuTKG ships
get_total_rank_multi(test_triples, score[K, n, N], ...). It ranks K diffusion samples of the same test day and returns
the ranks of the sample with the highest test MRR (raw MRR, then the filtered value of that sample). The same
best-of-K code sits commented out inside their get_total_rank. The released main.py draws one sample
(`for seed in range(1)`), and that is what our reproductions measured. This library re-runs the trained best
checkpoints with K_MAX samples per test day, records the filtered and raw rank of every sample for every question,
and computes post hoc:
  * single-sample MRR (what the released code reports, averaged over samples),
  * their selection rule at K = 1..K_MAX (expected value over random K-subsets of the K_MAX samples),
  * the honest K-sample ensemble (mean of the K score vectors; no label used),
  * the order-statistics law: gain(K) = sum_d n_d rho_d sigma_d e_K / N, with e_K = E[max of K standard normals],
    sigma_d the across-sample sd of day d's filtered MRR and rho_d its correlation with the raw MRR used to select,
  * the K that the law needs to close the paper-reproduction gap.
Their own get_total_rank_multi is run on the first K_CHECK samples of every CHECK_EVERY-th day, and the selection
replayed here must give the same value. Their own get_total_rank on sample 0 must give the same ranks as recorded.
"""
import os, sys, re, time, json, types, pickle, argparse
import numpy as np

K_MAX = 20
K_LIST = (1, 2, 3, 5, 10, 20)
ENS_K = (2, 5, 10, 20)
K_CHECK = 5
CHECK_EVERY = 10
N_DRAWS = 400          # joint random K-subset draws for E[best of K]
CHUNK = 5              # samples scored together (bounds GPU memory)

PAPER = {"freqdiff": {"ICEWS14": 50.9, "ICEWS18": 36.9, "ICEWS05-15": 54.7, "GDELT": 25.0},
         "nadex": {"ICEWS14": 49.03, "ICEWS18": 36.84, "ICEWS05-15": 52.17}}
# our earlier reproductions with the released one-sample code (test MRR x100, mean over seeds)
REPRO = {"freqdiff": {"ICEWS14": 44.00, "ICEWS18": 33.00, "ICEWS05-15": 48.28, "GDELT": 22.91},
         "nadex": {"ICEWS14": 38.39, "ICEWS18": 28.21, "ICEWS05-15": 41.16}}

_FD = {"ICEWS14": "d929cfff", "ICEWS18": "d929cfff", "ICEWS05-15": "d929cfff"}
UNITS = {
    "freqdiff": (
        [dict(model="freqdiff", ds=d, seed=2026, rel=f"closure_experts/ckpt/{d}_1e619462/fd_best.pkl")
         for d in ("ICEWS14", "ICEWS05-15", "ICEWS18")]
        + [dict(model="freqdiff", ds=d, seed=k, rel=f"freqdiff_seeds/ckpt/{d}_seed{k}_{h}/fd_best.pkl")
           for d in ("ICEWS14", "ICEWS05-15", "ICEWS18")
           for k, h in ((1, "d929cfff"), (2, "6b290580"), (3, "610d1feb"))]
        + [dict(model="freqdiff", ds="GDELT", seed=k, rel=f"gdelt_part{p}/ckpt/freqdiff_GDELT_seed{k}_{h}/fd_best.pkl")
           for p, k, h in ((1, 2026, "a845976b"), (2, 1, "8e990497"), (3, 2, "eaa9a875"), (4, 3, "8e390a6b"))]),
    "nadex": [dict(model="nadex", ds=d, seed=k, rel=f"nadex_seed{k}/ckpt/nadex_{d}_seed{k}_{h}/fd_best.pkl")
              for d in ("ICEWS14", "ICEWS05-15", "ICEWS18")
              for k, h in ((1, "4dfcd6f3"), (2, "eb937807"), (3, "d1539d06"))],
}
for _m in UNITS:   # run order: ICEWS14 first (fastest), GDELT last
    UNITS[_m].sort(key=lambda u: (["ICEWS14", "ICEWS05-15", "ICEWS18", "GDELT"].index(u["ds"]), u["seed"] % 2026))
    for _u in UNITS[_m]:
        _u["name"] = f"{_u['model']}_{_u['ds']}_seed{_u['seed']}"

# Text patches on the authors' main file (each site must be found exactly once).
_SAMPLE_LOOP = ("            for seed in range(1):\n", "            for seed in range(_AUD.k_for(time_idx)):\n")
_SCORE_LINE = ("            scores_rec_diffu = model.diffu_rep_pre(diffu_reps,ent_emb,history_tail_seq, one_hot_tail_seq)\n",
               "            scores_rec_diffu = _AUD.record(model, diffu_reps, ent_emb, history_tail_seq, one_hot_tail_seq, "
               "true_triples, all_ans_list[time_idx], query_time, time_idx)\n")
_SCORE_LINE = (_SCORE_LINE[0], _SCORE_LINE[1].replace("diffu_reps, ent_emb,", "diffu_reps, locals().get(\"ent_emb\"),"))
PATCHES = {
    "freqdiff": [_SAMPLE_LOOP, _SCORE_LINE,
                 ("    if args.test and not os.path.exists(model_state_file):\n",
                  "    if args.test:\n        _FD_RESUME.put_best(model_state_file)\n"
                  "    if args.test and not os.path.exists(model_state_file):\n")],
    "nadex": [_SAMPLE_LOOP, _SCORE_LINE,
              ("    if args.test:\n", "    if args.test:\n        _FD_RESUME.put_best(model_state_file)\n")],
}


class BestCk:
    """Stands in for PhaseCkpt: serves the trained best-validation checkpoint from a local file."""

    def __init__(self, path):
        self.path = path

    def load(self, name):
        if name != "fd_best":
            return None
        with open(self.path, "rb") as f:
            return pickle.load(f)


def _rng_get():
    import torch
    return dict(torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _rng_set(st):
    import torch
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


class Recorder:
    """Called by the patched test() once per test day with the K sample representations."""

    def __init__(self, U, K, nr, n_ent, n_days, log, partial=None, save_partial=None, every_min=10):
        self.U, self.K, self.nr, self.N, self.n_days, self.log = U, K, nr, n_ent, n_days, log
        self.days = [] if partial is None else list(partial["days"])
        self.start = len(self.days)
        self.resume_rng = None if partial is None else partial["rng"]
        self.save_partial, self.every, self.t_save = save_partial, every_min * 60, time.time()
        self.pending0, self.inside, self.mism0, self.checks = None, False, 0, [] if partial is None else list(partial["checks"])
        self.t0 = time.time()
        self.orig_rank = U.get_total_rank
        self.ens_k = [k for k in ENS_K if k <= K]

    # ---- hooks --------------------------------------------------------------------------------------------------
    def k_for(self, d):
        if d < self.start:
            return 0                       # finished in an earlier session: no sampling, no random numbers drawn
        if d == self.start and self.resume_rng is not None:
            _rng_set(self.resume_rng)      # the random state at the start of this day, saved by that session
            self.resume_rng = None
        return self.K

    def wrapped_rank(self, *a, **k):
        out = self.orig_rank(*a, **k)
        if self.pending0 is not None and not self.inside:
            got = out[1].detach().cpu().numpy().astype(np.int64)
            self.mism0 += int((got != self.pending0).sum())
            self.pending0 = None
        return out

    def _ranks(self, S, triples, all_ans):
        """Their filter and sort on a (k, n, N) stack: filtered and raw ranks, 1-indexed (same ops as _multi)."""
        import torch
        fr, rr = [], []
        tgt = triples[:, 2]
        for b in range(0, S.shape[1], 1000):
            fsb, sc = self.U.filter_score_obj_multi(triples[b:b + 1000], S[:, b:b + 1000].clone(), all_ans)
            fr.append(self.U.sort_and_rank_multi(fsb, tgt[b:b + 1000]))
            rr.append(self.U.sort_and_rank_multi(sc, tgt[b:b + 1000]))
            del fsb, sc
        return torch.cat(fr, -1) + 1, torch.cat(rr, -1) + 1

    def record(self, model, reps, ent_emb, hts, ohts, triples, all_ans, qtime, d):
        import torch
        n = len(triples)
        if d < self.start:
            return torch.zeros((n, self.N), device=triples.device)
        assert len(reps) == self.K, (len(reps), self.K)
        FR, RR, ens = [], [], {}
        cum = None
        S5 = None
        for c0 in range(0, self.K, CHUNK):
            S = torch.stack([model.diffu_rep_pre([r], ent_emb, hts, ohts) for r in reps[c0:c0 + CHUNK]])
            if c0 == 0:
                keep0 = S[0].clone()
                kc = min(K_CHECK, S.shape[0])
                if d % CHECK_EVERY == 0 and kc >= 2:
                    S5 = S[:kc].clone()
            f, r = self._ranks(S, triples, all_ans)
            FR.append(f.cpu()); RR.append(r.cpu())
            for j in range(S.shape[0]):
                cum = S[j].clone() if cum is None else cum + S[j]
                k = c0 + j + 1
                if k in ENS_K:
                    self.inside = True
                    _, efr, _, _ = self.orig_rank(triples, cum / k, all_ans, eval_bz=1000, select_type=3,
                                                  num_rel=self.nr, filer=True)
                    self.inside = False
                    ens[k] = efr.cpu().numpy().astype(np.int32)
            del S, f, r
        FR = torch.cat(FR, 0)
        RR = torch.cat(RR, 0)
        if S5 is not None:                 # their own function on the first K_CHECK samples vs the replay here
            self.inside = True
            # eval_bz = n: their _multi slices the sample axis by question batches, so it only works in one batch
            fm, _, _, _ = self.U.get_total_rank_multi(triples, S5, all_ans, eval_bz=max(1000, n), select_type=3,
                                                      num_rel=self.nr, filer=True)
            self.inside = False
            sel = int(torch.argmax(torch.mean(1.0 / RR[:S5.shape[0]].float(), -1)))
            mine = float(torch.mean(1.0 / FR[sel].float()))
            self.checks.append((d, float(fm), mine))
            if abs(float(fm) - mine) > 1e-6:
                raise RuntimeError(f"day {d}: their get_total_rank_multi gives {fm:.6f}, the replay gives {mine:.6f}")
            del S5
        self.days.append(dict(qtime=int(qtime), FR=FR.numpy().astype(np.int32), RR=RR.numpy().astype(np.int32),
                              ENS=np.stack([ens[k] for k in self.ens_k]).astype(np.int32) if self.ens_k
                              else np.zeros((0, n), np.int32)))
        self.pending0 = FR[0].numpy().astype(np.int64)
        done = len(self.days)
        if done == self.n_days or done % max(1, self.n_days // 10) == 0:
            el = time.time() - self.t0
            self.log(f"      day {done}/{self.n_days}: {el / 60:.1f} min this session, about "
                     f"{el / max(1, done - self.start) * (self.n_days - done) / 60:.1f} min left")
        if self.save_partial is not None and done < self.n_days and time.time() - self.t_save > self.every:
            self.save_partial(dict(days=self.days, rng=_rng_get(), checks=self.checks))
            self.t_save = time.time()
        return keep0


def _install_loaders(M, ev, ds, his_max_len):
    """The authors read per-day history files made by their unseen_event.py; these hooks compute the same arrays
    from the data in memory (as in all our earlier FreqDiff/NADEx runs)."""
    data = M.utils_entity.load_data(ds)
    tl, vl, sl = (M.utils_entity.split_by_time(x) for x in (data.train, data.valid, data.test))
    times = np.concatenate([np.array(sorted(set(x[:, 3]))) for x in (data.train, data.valid, data.test)])
    nr = data.num_rels
    seen = ev.SeenSeq(tl + vl + sl, times, nr, his_max_len)
    allf = np.concatenate([data.train, data.valid, data.test])[:, :4]
    inv = allf[:, [2, 1, 0, 3]].copy(); inv[:, 1] += nr
    tail = ev.TailHist(np.concatenate([allf, inv]), data.num_nodes, 2 * nr)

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
            t = int(re.search(r"h_r_history_seq_(-?\d+)", str(path)).group(1))

            class _B:
                def __getitem__(s2, rows):
                    rows = np.asarray(rows).astype(np.int64)

                    class _C:
                        def todense(s3):
                            return tail.dense(rows, t)
                    return _C()
            return _B()

    M.np, M.sp = _NP("np"), _SP("sp")
    M.write_pred_text = lambda *a, **k: None
    return data, len(sl)


def _args(src, main_file, argv):
    text = open(os.path.join(src, main_file), encoding="utf-8").read()
    ptxt = text[text.index("    parser = argparse.ArgumentParser"):text.index("    args = parser.parse_args()")]
    ns = {"argparse": argparse}
    exec("def _mk():\n" + ptxt + "    return parser\n", ns)
    return ns["_mk"]().parse_args(argv)


def check_patches(ev, repo, model):
    main_file = "main.py" if model == "freqdiff" else "main_NADEx.py"
    text = open(os.path.join(repo, "src", main_file), encoding="utf-8").read()
    for a, _ in PATCHES[model]:
        n = text.count(a)
        if n != 1:
            raise RuntimeError(f"{model} {main_file}: patch site found {n} times (expected 1): {a.strip()[:70]!r}")
    return main_file


def run_unit(u, ev, repo, shims, ckpt_path, log, K=K_MAX, partial=None, save_partial=None, every_min=10):
    """Test-only run of one trained checkpoint with K samples per test day. Returns the arrays to save."""
    model, ds, seed = u["model"], u["ds"], u["seed"]
    import torch
    gpu = 0
    if not torch.cuda.is_available():  # offline code test only: the authors call .cuda() unconditionally
        if os.environ.get("AUD_ALLOW_CPU") != "1":
            raise RuntimeError("no GPU: this notebook must run on a GPU machine")
        torch.Tensor.cuda = lambda self, *a, **k: self
        _to = torch.Tensor.to

        def _to_cpu(self, *a, **k):
            if a and isinstance(a[0], int):
                a = ("cpu",) + a[1:]
            return _to(self, *a, **k)
        torch.Tensor.to = _to_cpu
        gpu = -1
    if model == "freqdiff":
        dsn = ds
        ev._prepare_data(repo, ds, log)
    else:
        dsn = ev.NADEX_NAME[ds]
        ev._prepare_nadex_data(repo, dsn, log)
    src = os.path.join(repo, "src")
    for p in (shims, src):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("TQDM_DISABLE", "1")
    main_file = check_patches(ev, repo, model)
    resume = ev.FDResume(BestCk(ckpt_path), log, label=model)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        M = ev._load_patched_main(src, resume, main_file, PATCHES[model])
        argv = ["--dataset", dsn, "--n_epochs", "1", "--gpu", str(gpu), "--test"]
        if model == "freqdiff":
            argv += ["--seed", str(seed)]
        else:
            argv += ["--seed", str(seed)] + list(ev.NADEX_TEST_FLAGS[dsn])
        args = _args(src, main_file, argv)
        data, n_days = _install_loaders(M, ev, dsn, args.his_max_len)
        rec = Recorder(M.utils_entity, K, data.num_rels, data.num_nodes, n_days, log, partial, save_partial, every_min)
        M._AUD = rec
        M.utils_entity.get_total_rank = rec.wrapped_rank
        t0 = time.time()
        try:
            M.run_experiment(args)
        finally:
            M.utils_entity.get_total_rank = rec.orig_rank
    finally:
        os.chdir(cwd)
    if len(rec.days) != n_days:
        raise RuntimeError(f"{u['name']}: {len(rec.days)} test days recorded, expected {n_days}")
    n = np.array([d["FR"].shape[1] for d in rec.days])
    if rec.mism0 > max(2, int(1e-4 * n.sum())):
        raise RuntimeError(f"{u['name']}: their get_total_rank on sample 0 disagrees with the recorded ranks on "
                           f"{rec.mism0} of {n.sum()} questions")
    out = dict(qtime=np.array([d["qtime"] for d in rec.days]), n=n,
               FR=np.concatenate([d["FR"] for d in rec.days], 1), RR=np.concatenate([d["RR"] for d in rec.days], 1),
               ENS=np.concatenate([d["ENS"] for d in rec.days], 1), ens_k=np.array(rec.ens_k, np.int64),
               checks=np.array(rec.checks, np.float64).reshape(-1, 3), mism0=np.array(rec.mism0),
               seconds=np.array(time.time() - t0), K=np.array(K))
    log(f"    {u['name']}: {n.sum()} test questions, {len(n)} days, K = {K}; their function matched the replay on "
        f"{len(rec.checks)} check days; sample-0 rank mismatches {rec.mism0}; {(time.time() - t0) / 60:.1f} min")
    return out


# ------------------------------------------------------------------------------------------------- analysis
def e_max(K):
    """E[max of K iid standard normals], by quadrature (exact to ~1e-9 for K up to 1e15)."""
    from scipy.stats import norm
    x = np.linspace(-12, 12, 200001)
    if K == 1:
        return 0.0
    logF = norm.logcdf(x)
    dens = K * norm.pdf(x) * np.exp((K - 1) * logF)
    return float(np.trapezoid(x * dens, x) if hasattr(np, "trapezoid") else np.trapz(x * dens, x))


def k_needed(target_e):
    """Smallest K (on a log grid up to 1e15) with e_max(K) >= target_e; None if beyond 1e15."""
    if target_e <= 0:
        return 1
    lo, hi = 1, 10 ** 15
    if e_max(hi) < target_e:
        return None
    while hi / lo > 1.01 and hi - lo > 1:
        mid = int(np.sqrt(lo * hi)) if hi > 100 * lo else (lo + hi) // 2
        if e_max(mid) >= target_e:
            hi = mid
        else:
            lo = mid
    return hi


def analyse_unit(a, model, ds, seed=0):
    rng = np.random.default_rng(1234 + seed)
    FR, RR, n = a["FR"].astype(np.float64), a["RR"].astype(np.float64), a["n"]
    K, N = FR.shape[0], int(n.sum())
    off = np.concatenate([[0], np.cumsum(n)])
    D = len(n)
    SF = np.stack([(1.0 / FR[:, off[d]:off[d + 1]]).sum(1) for d in range(D)])     # (D, K) filtered RR sums
    SR = np.stack([(1.0 / RR[:, off[d]:off[d + 1]]).sum(1) for d in range(D)])     # (D, K) raw RR sums (selection)
    single = SF.sum(0) / N * 100                                                     # per-sample test MRR
    mu = float(single.mean())
    out = dict(model=model, ds=ds, seed=seed, N=N, days=D, K=K, single_mean=mu,
               single_sd=float(single.std(ddof=1)) if K > 1 else 0.0)
    best, oracle = {}, {}
    for k in K_LIST:
        if k > K:
            continue
        vals, ovals = [], []
        draws = 1 if k == K else N_DRAWS
        for _ in range(draws):
            idx = np.argsort(rng.random((D, K)), 1)[:, :k] if k < K else np.tile(np.arange(K), (D, 1))
            # torch.argmax over the subset in stacking order: first maximum wins (np.argmax does the same)
            sel = idx[np.arange(D), np.argmax(np.take_along_axis(SR / n[:, None], idx, 1).astype(np.float32), 1)]
            vals.append(SF[np.arange(D), sel].sum() / N * 100)
            osel = idx[np.arange(D), np.argmax(np.take_along_axis(SF, idx, 1), 1)]
            ovals.append(SF[np.arange(D), osel].sum() / N * 100)
        best[k] = (float(np.mean(vals)), float(np.std(vals)))
        oracle[k] = float(np.mean(ovals))
    out["best_of_k"] = {str(k): v[0] for k, v in best.items()}
    out["best_of_k_draw_sd"] = {str(k): v[1] for k, v in best.items()}
    out["oracle_filtered_of_k"] = {str(k): v for k, v in oracle.items()}
    out["ensemble"] = {str(k): float(np.mean(1.0 / a["ENS"][i].astype(np.float64)) * 100)
                       for i, k in enumerate(a["ens_k"]) if k <= K}
    # order-statistics law
    f = SF / n[:, None]
    r = SR / n[:, None]
    sd_f = f.std(1, ddof=1)
    cf, cr = f - f.mean(1, keepdims=True), r - r.mean(1, keepdims=True)
    den = np.sqrt((cf ** 2).sum(1) * (cr ** 2).sum(1))
    rho = np.where(den > 0, (cf * cr).sum(1) / np.where(den > 0, den, 1), 0.0)
    A = float((n * rho * sd_f).sum() / N * 100)            # predicted gain per unit of e_K, in MRR points
    out["law_A"] = A
    out["law"] = {str(k): dict(pred=A * e_max(k), meas=best[k][0] - mu) for k in best if k > 1}
    # sqrt(n) law: the day's sd from the per-question across-sample variance, if questions' noise is independent
    tau2 = np.array([(1.0 / FR[:, off[d]:off[d + 1]]).var(0, ddof=1).mean() for d in range(D)])
    pred_sd = np.sqrt(tau2 / n)
    out["sqrt_n_ratio"] = float((n * sd_f).sum() / max(1e-12, (n * pred_sd).sum()))
    out["rho_mean"] = float((n * rho).sum() / N)
    out["tau_mean"] = float(np.sqrt((n * tau2).sum() / N))
    paper = PAPER.get(model, {}).get(ds)
    if paper is not None:
        gap = paper - mu
        out["paper"], out["gap"] = paper, gap
        out["gap_closed"] = {str(k): (best[k][0] - mu) / gap if gap > 0 else None for k in best}
        out["K_needed_by_law"] = k_needed(gap / A) if A > 0 and gap > 0 else None
    chk = a["checks"]
    out["check_days"] = int(len(chk))
    out["check_max_diff"] = float(np.abs(chk[:, 1] - chk[:, 2]).max()) if len(chk) else None
    out["sample0_mismatch"] = int(a["mism0"])
    out["minutes"] = float(a["seconds"]) / 60
    return out


def summarise(results):
    """results: {unit name: analyse_unit output}. Groups by (model, dataset), mean and sd over seeds, verdicts."""
    groups = {}
    for r in results.values():
        groups.setdefault((r["model"], r["ds"]), []).append(r)
    S = {}
    for (m, ds), rs in groups.items():
        def ms(get):
            v = np.array([get(r) for r in rs], np.float64)
            return [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
        Ks = sorted({int(k) for r in rs for k in r["best_of_k"]})
        g = dict(model=m, ds=ds, seeds=sorted(r["seed"] for r in rs), single=ms(lambda r: r["single_mean"]),
                 best_of_k={str(k): ms(lambda r, k=k: r["best_of_k"][str(k)]) for k in Ks},
                 ensemble={k: ms(lambda r, k=k: r["ensemble"][k]) for k in rs[0]["ensemble"]},
                 law_A=ms(lambda r: r["law_A"]), sqrt_n_ratio=ms(lambda r: r["sqrt_n_ratio"]),
                 paper=rs[0].get("paper"), repro=REPRO.get(m, {}).get(ds))
        if g["paper"] is not None:
            gap = g["paper"] - g["single"][0]
            kmax = str(max(Ks))
            g["gap"] = gap
            g["gap_closed_at_Kmax"] = (g["best_of_k"][kmax][0] - g["single"][0]) / gap if gap > 0 else None
            kn = [r.get("K_needed_by_law") for r in rs]
            g["K_needed_by_law"] = None if any(k is None for k in kn) else int(np.median(kn))
        law_ok = []
        for r in rs:
            for k, v in r["law"].items():
                if v["meas"] > 0.05:
                    law_ok.append(abs(v["pred"] / v["meas"] - 1) <= 0.2)
        g["law_within_20pct"] = [int(sum(law_ok)), len(law_ok)]
        S[f"{m}|{ds}"] = g
    verdict = {}
    for m in sorted({g["model"] for g in S.values()}):
        icews = [g for g in S.values() if g["model"] == m and g["ds"].startswith("ICEWS") and g.get("gap_closed_at_Kmax") is not None]
        half = sum(g["gap_closed_at_Kmax"] >= 0.5 for g in icews)
        quarter = sum(g["gap_closed_at_Kmax"] >= 0.25 for g in icews)
        if len(icews) < 3:
            verdict[m] = f"incomplete ({len(icews)} of 3 ICEWS datasets)"
        elif half >= 2:
            verdict[m] = "H-sel SUPPORTED: best-of-K selection on test closes >= 50% of the gap on >= 2 of 3 ICEWS sets"
        elif quarter == 0:
            verdict[m] = "H-sel REJECTED: best-of-K selection closes < 25% of the gap on every ICEWS set"
        else:
            verdict[m] = f"H-sel PARTIAL: >= 50% on {half}, >= 25% on {quarter} of 3 ICEWS sets"
    return S, verdict


def report(results, S, verdict, kmax):
    L = ["# Best-of-K audit of the released FreqDiff and NADEx evaluation", "",
         "Test MRR x100. *single* = one diffusion sample per question, as the released main.py runs (mean over the "
         f"{kmax} recorded samples, then over seeds). *best-of-K* = their unused get_total_rank_multi: per test day, "
         "keep the sample with the highest test MRR (expected value over random K-subsets). *ensemble-K* = mean of "
         "K score vectors (uses no label; a legitimate test-time method). Paper = the number in their paper.", "",
         "## Verdict (pre-registered in run log #128)", ""]
    L += [f"- **{m}**: {v}" for m, v in verdict.items()]
    L += ["", "## Main table (mean ± sd over seeds)", ""]
    ks = [k for k in K_LIST if k <= kmax and k > 1]
    ek_all = sorted({int(k) for g in S.values() for k in g["ensemble"]})
    L.append("| model | dataset | seeds | paper | our earlier repro | single | " + " | ".join(f"best-of-{k}" for k in ks)
             + f" | ensemble-{ek_all[-1] if ek_all else '-'} | gap closed at K={kmax} | K the law needs |")
    L.append("|" + "---|" * (9 + len(ks)))
    for key in sorted(S, key=lambda x: (x.split("|")[0], ["ICEWS14", "ICEWS05-15", "ICEWS18", "GDELT"].index(x.split("|")[1]))):
        g = S[key]
        f = lambda v: f"{v[0]:.2f} ± {v[1]:.2f}"
        ek = str(ek_all[-1]) if ek_all else None
        gc = g.get("gap_closed_at_Kmax")
        kn = g.get("K_needed_by_law")
        L.append(f"| {g['model']} | {g['ds']} | {len(g['seeds'])} | {g['paper'] if g['paper'] is not None else '-'} | "
                 f"{g['repro'] if g['repro'] is not None else '-'} | {f(g['single'])} | "
                 + " | ".join(f(g["best_of_k"][str(k)]) if str(k) in g["best_of_k"] else "-" for k in ks)
                 + f" | {f(g['ensemble'][ek]) if ek in g['ensemble'] else '-'} | {('%.0f%%' % (100 * gc)) if gc is not None else '-'} | "
                 + (f"{kn:.3g}" if kn is not None else ("> 1e15" if g["paper"] is not None else "-")) + " |")
    L += ["", "## Order-statistics law: predicted vs measured gain of best-of-K (MRR points)", "",
          "gain(K) = Σ_d n_d ρ_d σ_d e_K / N. σ_d: across-sample sd of day d's filtered MRR; ρ_d: its correlation with "
          "the raw MRR that selects; e_K = E[max of K standard normals]. The √n ratio compares the measured σ_d with "
          "τ_d/√n_d (per-question noise independent across questions); 1.0 means the day-level spread is pure "
          "per-question sampling noise.", "",
          "| unit | ρ (mean) | τ (per-question RR sd) | √n ratio | " + " | ".join(f"K={k} pred / meas" for k in ks) + " |",
          "|" + "---|" * (4 + len(ks))]
    for name in sorted(results):
        r = results[name]
        L.append(f"| {name} | {r['rho_mean']:.2f} | {r['tau_mean']:.3f} | {r['sqrt_n_ratio']:.2f} | "
                 + " | ".join(f"{r['law'][str(k)]['pred']:.2f} / {r['law'][str(k)]['meas']:.2f}" if str(k) in r["law"] else "-"
                              for k in ks) + " |")
    L += ["", "## Integrity checks", ""]
    for name in sorted(results):
        r = results[name]
        L.append(f"- {name}: their get_total_rank_multi matched the replayed selection on {r['check_days']} check days "
                 f"(max |diff| {r['check_max_diff'] if r['check_max_diff'] is not None else float('nan'):.1e}); "
                 f"their get_total_rank on sample 0 disagreed with the recorded ranks on {r['sample0_mismatch']} "
                 f"questions; {r['minutes']:.1f} min")
    return "\n".join(L) + "\n"
'''
    PARITY_SRC = r'''"""Library parity of the FreqDiff test pass: our plain-PyTorch DGL / torch_scatter stand-in vs native DGL.

One trained checkpoint is tested with the authors' own --test path (through audit_lib.run_unit with K = 1, which
records every question's filtered and raw rank). All diffusion noise is drawn from one CPU generator with a fixed seed
and then moved to the device, so the two runs see identical noise whatever the device; dropout is off at test time.
So any difference between runs comes from the graph library and from floating-point order on the device.

Usage (each run in its own process):
  python dgl_parity.py MODE DEVICE CODE_DIR REPO SHIMS CKPT OUT.npz [DATASET SEED]
    MODE   shim | native   (native: the stand-in folder is NOT put on sys.path, so `import dgl` is the real DGL)
    DEVICE cuda | cpu"""
import os, sys, time
import numpy as np
mode, device, code_dir, repo, shims, ckpt, out = sys.argv[1:8]
DS = sys.argv[8] if len(sys.argv) > 8 else "ICEWS14"
SEED = int(sys.argv[9]) if len(sys.argv) > 9 else 1
assert mode in ("shim", "native") and device in ("cuda", "cpu")
sys.path.insert(0, code_dir)
import torch
if device == "cpu":
    os.environ["AUD_ALLOW_CPU"] = "1"
elif not torch.cuda.is_available():
    raise SystemExit("DEVICE=cuda but no GPU is visible")
_gen = torch.Generator().manual_seed(20261220)
_randn_like = torch.randn_like


def _shared_noise(x, *a, **k):      # identical noise on every device: drawn on the CPU, then moved
    return torch.randn(tuple(x.shape), generator=_gen, dtype=torch.float32).to(device=x.device, dtype=x.dtype)


torch.randn_like = _shared_noise
import ev_lib as ev, audit_lib as au
if mode == "native":
    import shutil
    _ns = os.path.join(os.path.dirname(os.path.abspath(out)), "_no_shims")   # the other stubs, but no dgl / torch_scatter
    shutil.rmtree(_ns, ignore_errors=True)
    shutil.copytree(shims, _ns, ignore=lambda d, names: [n for n in names if d == shims and n in ("dgl", "torch_scatter")])
    shims = _ns
if mode == "native" and device == "cpu":   # real DGL refuses the authors' device index -1 (the stand-in ignores it)
    sys.path.insert(0, shims)
    import dgl as _dgl
    _dto = _dgl.DGLGraph.to
    _dgl.DGLGraph.to = lambda self, dev, **k: _dto(self, "cpu" if isinstance(dev, int) and dev < 0 else dev, **k)
U = dict(model="freqdiff", ds=DS, seed=SEED, name=f"parity_{DS}_seed{SEED}_{mode}_{device}")
t0 = time.time()
arr = au.run_unit(U, ev, repo, shims, ckpt, print, K=1)
import dgl, torch_scatter
info = dict(mode=mode, device=device, torch=torch.__version__, dgl_file=dgl.__file__, dgl_version=getattr(dgl, "__version__", "stand-in"),
            scatter_file=torch_scatter.__file__, gpu=torch.cuda.get_device_name(0) if device == "cuda" else "")
if mode == "native":
    assert "shims" not in dgl.__file__ and "shims" not in torch_scatter.__file__, (dgl.__file__, torch_scatter.__file__)
else:
    assert os.path.abspath(shims) in os.path.abspath(dgl.__file__), dgl.__file__
np.savez(out, FR=arr["FR"][0], RR=arr["RR"][0], n=arr["n"], seconds=np.array(time.time() - t0),
         info=np.array(repr(info)))
print("PARITY_DONE", repr(info), "MRR", float(np.mean(1.0 / arr["FR"][0].astype(float))), flush=True)
'''
    _dir = os.path.join(WORK, "code")
    os.makedirs(_dir, exist_ok=True)
    for _name, _src in (("ev_lib", EV_SRC), ("audit_lib", AU_SRC)):
        with open(os.path.join(_dir, _name + ".py"), "w") as _f:
            _f.write(_src)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    for _name in ("audit_lib", "ev_lib"):
        sys.modules.pop(_name, None)
    ev = importlib.import_module("ev_lib")
    au = importlib.import_module("audit_lib")
    print(f"libraries loaded: ev_lib {len(EV_SRC.splitlines())} lines, audit_lib {len(AU_SRC.splitlines())} lines", flush=True)
    return PARITY_SRC, au, ev


@app.cell
def _(HOST, WORK, au, ev, os):
    # ---- BUCKET: set HF_BUCKET and HF_TOKEN, or the *_LOCAL_BUCKET folder below. ---------------
    MODEL = "freqdiff"
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _local = os.environ.get("AUD_LOCAL_BUCKET")   # a folder to use instead of a bucket
    _ld = os.path.abspath(_local) if _local else None
    HF_BUCKET, HF_TOKEN, _src = ev.find_credentials(WORK, os.getcwd())
    STORE = ev.Store(os.path.join(WORK, "store"), HF_BUCKET, HF_TOKEN, prefix="dgl_parity", local_dir=_ld)
    LOG_REL = f"logs/{MODEL}_{HOST}.log"
    ev.set_logfile(STORE._lpath(LOG_REL))
    _ok, _msg = STORE.probe(HOST)
    ev.log(f"bucket {'(local test folder)' if _local else HF_BUCKET}/dgl_parity: {'OK' if _ok else 'FAILED'} - {_msg}")
    if not _ok:
        raise RuntimeError("The Hugging Face bucket is not writable, so results would be lost. " + _msg)
    READ = {_top: ev.Store(os.path.join(WORK, "ckread", _top), HF_BUCKET, HF_TOKEN, prefix=_top, local_dir=_ld)
            for _top in ("freqdiff_seeds", "closure_experts")}
    return LOG_REL, MODEL, READ, STORE


@app.cell
def _(PARITY_SRC, READ, STORE, WORK, au, ev, os, sys):
    # ---- PREFLIGHT: checkpoints, code, the native-DGL environment ------------------------------------------------------
    import subprocess as sp_par
    CKPTS = [("ICEWS14", 2026, "closure_experts", "ckpt/ICEWS14_1e619462/fd_best.pkl")] + [
        ("ICEWS14", _k, "freqdiff_seeds", f"ckpt/ICEWS14_seed{_k}_{_h}/fd_best.pkl")
        for _k, _h in ((1, "d929cfff"), (2, "6b290580"), (3, "610d1feb"))] + [
        ("ICEWS18", 1, "freqdiff_seeds", "ckpt/ICEWS18_seed1_d929cfff/fd_best.pkl")]
    _only = os.environ.get("PAR_ONLY")   # offline test hook only, e.g. "ICEWS14:1"
    if _only:
        CKPTS = [c for c in CKPTS if f"{c[0]}:{c[1]}" in _only.split(",")]
    for _ds, _seed, _top, _rel in CKPTS:
        if not READ[_top].get(_rel):
            raise FileNotFoundError(f"checkpoint {_top}/{_rel} could not be downloaded")
    _repo_env = os.environ.get("AUD_FD_REPO")   # offline test hook only
    REPO = os.path.abspath(_repo_env) if _repo_env else ev.fetch_freqdiff(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    au.check_patches(ev, REPO, "freqdiff")
    for _ds in sorted({c[0] for c in CKPTS}):
        ev._prepare_data(REPO, _ds, ev.log)
    CODE = os.path.join(WORK, "code")
    with open(os.path.join(CODE, "dgl_parity.py"), "w") as _f:
        _f.write(PARITY_SRC)
    # native DGL: micromamba (GitHub release) -> conda env with torch 2.3 CPU, DGL 2.4 and torch_scatter
    MM = os.environ.get("PAR_MICROMAMBA") or os.path.join(WORK, "mm", "bin", "micromamba")   # env: offline test hook
    if not os.path.exists(MM):
        os.makedirs(os.path.join(WORK, "mm"), exist_ok=True)
        _t = ev.download("https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2",
                         os.path.join(WORK, "mm", "mm.tar.bz2"), expect_min_bytes=1_000_000)
        sp_par.run(["tar", "xjf", _t, "-C", os.path.join(WORK, "mm"), "bin/micromamba"], check=True)
    ENV_CPU = os.environ.get("PAR_ENV_CPU") or os.path.join(WORK, "dglenv_cpu")              # env: offline test hook
    _menv = dict(os.environ, MAMBA_ROOT_PREFIX=os.path.join(WORK, "mm", "root"))
    _probe = [MM, "run", "-p", ENV_CPU, "python", "-c",
              "import torch, dgl, torch_scatter; print(torch.__version__, dgl.__version__, torch_scatter.__version__)"]
    _r = sp_par.run(_probe, capture_output=True, text=True, env=_menv)
    if _r.returncode != 0:
        ev.log("    creating the native-DGL CPU environment (torch 2.3, DGL 2.4, torch_scatter)")
        _c = sp_par.run([MM, "create", "-y", "-p", ENV_CPU, "-c", "dglteam/label/th23_cpu", "-c", "pytorch", "-c", "conda-forge",
                      "python=3.11", "pytorch=2.3.0", "cpuonly", "dgl=2.4.0", "pytorch_scatter", "numpy", "scipy", "pandas",
                      "tqdm", "pydantic", "pyyaml", "psutil"], capture_output=True, text=True, env=_menv)
        if _c.returncode != 0:
            raise RuntimeError("micromamba could not create the native-DGL environment:\n" + _c.stdout[-3000:] + _c.stderr[-3000:])
        _r = sp_par.run(_probe, capture_output=True, text=True, env=_menv)
        if _r.returncode != 0:
            raise RuntimeError("native DGL does not import:\n" + _r.stdout + _r.stderr)
    NATIVE_VERSIONS = _r.stdout.strip().splitlines()[-1]
    ev.log(f"preflight OK: {len(CKPTS)} checkpoints, FreqDiff at {REPO}, native env: torch / dgl / torch_scatter = {NATIVE_VERSIONS}")
    return CKPTS, CODE, ENV_CPU, MM, NATIVE_VERSIONS, REPO, SHIMS, sp_par


@app.cell
def _(CKPTS, CODE, ENV_CPU, LOG_REL, MM, READ, REPO, SHIMS, STORE, WORK, ev, np, os, sp_par, sys, torch):
    # ---- RUN: three test passes per checkpoint (stand-in GPU, stand-in CPU, native DGL CPU), each in its own process -----
    _menv = dict(os.environ, MAMBA_ROOT_PREFIX=os.path.join(WORK, "mm", "root"))
    _gpu_ok = torch.cuda.is_available()
    RUNS = {}
    for _ds, _seed, _top, _rel in CKPTS:
        _ck = READ[_top]._lpath(_rel)
        for _mode, _dev in (("shim", "cuda"), ("shim", "cpu"), ("native", "cpu")):
            if _dev == "cuda" and not _gpu_ok:
                ev.log(f"    {_ds} seed {_seed} {_mode}/{_dev}: skipped (no GPU; offline test only)"); continue
            _key = f"{_ds}_seed{_seed}_{_mode}_{_dev}"
            _arel = f"arrays/{_key}.npz"
            if not STORE.get(_arel):
                _out = STORE._lpath(_arel); os.makedirs(os.path.dirname(_out), exist_ok=True)
                _cmd = ([sys.executable] if _mode == "shim" else [MM, "run", "-p", ENV_CPU, "python"]) + [
                    os.path.join(CODE, "dgl_parity.py"), _mode, _dev, CODE, REPO, SHIMS, _ck, _out + ".tmp.npz", _ds, str(_seed)]
                ev.log(f"    {_key}: running")
                _r = sp_par.run(_cmd, capture_output=True, text=True, env=_menv)
                _logrel = f"logs/{_key}.txt"
                _lp = STORE._lpath(_logrel); os.makedirs(os.path.dirname(_lp), exist_ok=True)
                with open(_lp, "w") as _f:
                    _f.write(_r.stdout[-200000:] + "\n--- stderr ---\n" + _r.stderr[-200000:])
                STORE.put(_logrel)
                if _r.returncode != 0 or "PARITY_DONE" not in _r.stdout:
                    raise RuntimeError(f"{_key} failed (log {_logrel}):\n" + _r.stderr[-4000:])
                os.replace(_out + ".tmp.npz", _out)
                if not STORE.put(_arel):
                    raise RuntimeError(f"upload of {_arel} failed")
            with np.load(STORE._lpath(_arel)) as _z:
                RUNS[_key] = dict(FR=_z["FR"].astype(np.float64), info=str(_z["info"]), seconds=float(_z["seconds"]))
            ev.log(f"    {_key}: test MRR {100 * np.mean(1 / RUNS[_key]['FR']):.4f} ({RUNS[_key]['seconds'] / 60:.1f} min)")
        STORE.put(LOG_REL)
    # native DGL on the GPU: does DGL's CUDA build for torch 2.3 run on this card at all? (recorded, never required)
    GPU_NATIVE = "not tried (no GPU)"
    if _gpu_ok and not STORE.read_json("results/native_gpu_probe.json"):
        _envg = os.path.join(WORK, "dglenv_cu121")
        _c = sp_par.run([MM, "create", "-y", "-p", _envg, "-c", "dglteam/label/th23_cu121", "-c", "pytorch", "-c", "nvidia",
                      "-c", "conda-forge", "python=3.11", "pytorch=2.3.0", "pytorch-cuda=12.1", "dgl=2.4.0.th23.cu121"],
                     capture_output=True, text=True, env=_menv)
        if _c.returncode != 0:
            GPU_NATIVE = "environment could not be created: " + (_c.stderr or _c.stdout)[-600:]
        else:
            _t = ("import torch, dgl; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); "
                  "g = dgl.graph(([0, 1], [1, 2])).to('cuda'); g.ndata['h'] = torch.ones(3, 4, device='cuda'); "
                  "import dgl.function as fn; g.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h')); print('OK', g.ndata['h'].sum().item())")
            _r = sp_par.run([MM, "run", "-p", _envg, "python", "-c", _t], capture_output=True, text=True, env=_menv)
            GPU_NATIVE = ("runs: " + _r.stdout.strip()) if _r.returncode == 0 and "OK" in _r.stdout else (
                "fails on this card: " + (_r.stderr or _r.stdout).strip()[-600:])
        STORE.write_json("results/native_gpu_probe.json", dict(result=GPU_NATIVE))
    elif _gpu_ok:
        GPU_NATIVE = STORE.read_json("results/native_gpu_probe.json")["result"]
    ev.log(f"    native DGL on this GPU: {GPU_NATIVE[:300]}")
    return GPU_NATIVE, RUNS


@app.cell
def _(CKPTS, GPU_NATIVE, LOG_REL, NATIVE_VERSIONS, RUNS, STORE, ev, mo, np, os, torch):
    # ---- REPORT --------------------------------------------------------------------------------------------------------
    _L = ["# DGL stand-in vs native DGL (FreqDiff test pass, identical noise)", "",
          f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'} | torch {torch.__version__} | "
          f"native env (torch / DGL / torch_scatter): {NATIVE_VERSIONS}", "",
          "| checkpoint | MRR stand-in GPU | MRR stand-in CPU | MRR native DGL CPU | identical ranks GPU vs native | "
          "identical ranks CPU stand-in vs native | max RR diff GPU vs native |", "|---|---|---|---|---|---|---|"]
    _res = {}
    for _ds, _seed, _t, _r in CKPTS:
        _k = f"{_ds}_seed{_seed}"
        _g, _c, _n = (RUNS.get(f"{_k}_{m}") for m in ("shim_cuda", "shim_cpu", "native_cpu"))
        _m = lambda x: f"{100 * np.mean(1 / x['FR']):.4f}" if x else "-"
        _same = lambda a, b: f"{100 * np.mean(a['FR'] == b['FR']):.2f}%" if a and b else "-"
        _mx = f"{np.max(np.abs(1 / _g['FR'] - 1 / _n['FR'])):.4f}" if _g and _n else "-"
        _L.append(f"| {_k} | {_m(_g)} | {_m(_c)} | {_m(_n)} | {_same(_g, _n)} | {_same(_c, _n)} | {_mx} |")
        _res[_k] = {m: (100 * float(np.mean(1 / x["FR"])) if x else None) for m, x in (("shim_cuda", _g), ("shim_cpu", _c), ("native_cpu", _n))}
        _res[_k]["identical_gpu_native"] = float(np.mean(_g["FR"] == _n["FR"])) if _g and _n else None
        _res[_k]["identical_cpu_native"] = float(np.mean(_c["FR"] == _n["FR"])) if _c and _n else None
    _L += ["", f"Native DGL on this GPU: {GPU_NATIVE}", ""]
    REPORT = "\n".join(_L) + "\n"
    STORE.write_json("results/dgl_parity.json", dict(results=_res, native_versions=NATIVE_VERSIONS, native_gpu=GPU_NATIVE))
    _p = STORE._lpath("reports/REPORT.md")
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(REPORT)
    if not STORE.put("reports/REPORT.md"):
        raise RuntimeError("upload of the report failed")
    STORE.put(LOG_REL)
    mo.md(REPORT)
    return


if __name__ == "__main__":
    app.run()
