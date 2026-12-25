# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "pandas",
#     "lightgbm",
#     "tqdm",
#     "huggingface_hub>=1.5",
# ]
# ///
# TiRGN reproduction, seed 0: ICEWS14, YAGO, WIKI. Fully independent notebook. One notebook, no buttons, no time limit. Every result goes to the Hugging Face bucket.

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TiRGN reproduction, seed 0: ICEWS14, YAGO, WIKI

    **What runs:** TiRGN (Li et al., IJCAI 2022) from the authors' own code at a pinned commit
    (github.com/Liyyy2122/TiRGN, 4b74c98), with the command its README gives for each dataset, on the RE-GCN
    splits that every method in our tables uses (TiRGN ships them byte-identical; our ICEWS14 is their folder
    `ICEWS14s`, run with their ICEWS14 command). Their `main.py` trains for its default 500 epochs (no early stop),
    validates after every epoch from epoch 1, keeps the epoch with the best RAW validation MRR (their rule) and tests it
    with ground-truth history, as in their paper.

    **Unchanged:** their model, layers, loss, scores, argument defaults (read from their `main.py`) and ranking.
    **Adapters (logged, no effect on results):** a plain-PyTorch stand-in for the few DGL calls (the same one matched
    native DGL 2.1.0 to 1e-5 on FreqDiff); their per-time history files (`get_history.py`) computed in memory with the
    same 0/1 content (checked against their script's logic in preflight); `main.py`'s loop as a function with exact
    resume; seeds for python, numpy and torch (their code sets none).

    **Two numbers per run:** their time-aware filtered MRR (ties broken by sort order) and the same scores with ties
    counted half (our rule for every method), plus Hits@1/3/10, every epoch's validation, and a dump of the 100
    best-scored entities of every test question (`arrays/`).

    **Time.** about 4 to 7 hours (ICEWS14 about 3 to 5 h, YAGO and WIKI about 1 h together) on molab's GPU, calibrated from the measured molab epoch times of FreqDiff, which uses the
    same RE-GCN graph encoder (ICEWS14 22 s, ICEWS18 3.0 min, ICEWS05-15 2.6 min per epoch); TiRGN would run 500 epochs; this version stops once raw validation MRR has not improved for 20 epochs, then tests the best-validation weights.
    The log prints the real minutes of every epoch. Needs the GPU (their code calls `.cuda()`).

    This notebook is fully independent (its own bucket folder `tirgn_small_seed0/`), so it can run on its own machine at the same
    time as the other seeds and groups. Checkpoints go to the bucket every 10 minutes (model, optimiser, every random
    state, position inside the epoch), so a crash resumes exactly; finished datasets are skipped. No retries: if
    anything fails, the notebook stops at once with the full error.

    **Results.** `hf://buckets/<bucket>/tirgn_small_seed0/`: `results/*.json`, `arrays/*.npz`, `reports/REPORT.md`, `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP -----------------------------------------------------------------------------------------------
    import os, sys, subprocess, importlib
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for _pkg in ("lightgbm", "tqdm", "pandas"):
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
    # ---- LIBRARY (bucket, claims, closure cells, FreqDiff driver, expert arbiter) ------------------------------------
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


DUMP_CANDIDATES = False   # not needed here: only the MRR per seed is reported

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
ARMS = {"full": [], "no_neural": ["neural", "neural_top50", "graph", "graph_top50"]}   # probe: data-volume test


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


TIRGN_PATIENCE = 20   # epochs without a raw-valid improvement before stopping (main.py has none; 500 epochs ~4 days)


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
        if st["best_epoch"] >= 1 and st["epoch"] - st["best_epoch"] > TIRGN_PATIENCE:   # early stop on VALID only
            log(f"    TiRGN {ds}: early stop before epoch {st['epoch']}: raw valid MRR has not improved for "
                f"{st['epoch'] - 1 - st['best_epoch']} epochs (best {st['best_mrr']:.4f} at epoch {st['best_epoch']}, "
                f"patience {TIRGN_PATIENCE}); testing the best-validation weights")
            break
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
'''
    import types as _types
    ev = _types.ModuleType("ev")
    exec(compile(LIB_SRC, "ev_lib", "exec"), ev.__dict__)
    return (ev,)


@app.cell
def _(SMOKE, os):
    # ---- CONFIG (fixed before seeing any test result; no tuning on test) -------------------------------------------
    CFG = dict(datasets=['ICEWS14', 'YAGO', 'WIKI'], seed=0, prefix="tirgn_small_seed0")
    FD = dict(n_epochs=None, every_min=10)   # None = their main.py default (500 epochs)
    if SMOKE:
        CFG.update(datasets=os.environ.get("EV_SMOKE_DS", "YAGO").split(","), prefix="tirgn_small_seed0_smoke")
        FD.update(n_epochs=int(os.environ.get("EV_SMOKE_EPOCHS", "2")), every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
    return CFG, FD


@app.cell
def _(CFG, ev, os):
    # ---- BUCKET: credentials, probe (stops here if results could not be saved) ------------------------------------
    import socket
    WORK = os.path.abspath(os.environ.get("EV_WORK", "ex_work"))
    os.makedirs(WORK, exist_ok=True)
    HOST = f"{socket.gethostname()}-{os.getpid()}"
    _local = os.environ.get("EV_LOCAL_BUCKET")   # a folder to use instead of a bucket
    # Settings you supply: HF_BUCKET (owner/name of a Hugging Face storage bucket you can write to) and HF_TOKEN. Or set the
    # *_LOCAL_BUCKET variable below to a folder; then nothing is uploaded and no account is needed.
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _b, _t, _src = ev.find_credentials(WORK, os.getcwd())
    STORE = ev.Store(WORK, _b, _t, prefix=CFG["prefix"], local_dir=os.path.abspath(_local) if _local else None)
    ev.set_logfile(os.path.join(WORK, "logs", f"{HOST}.log"))
    _ok, _msg = STORE.probe(HOST)
    ev.log(f"bucket {'(test folder)' if _local else _b} from {_src}: {'OK' if _ok else 'FAILED'} - {_msg}")
    if not _ok:
        raise RuntimeError("The Hugging Face bucket is not writable, so results would be lost. " + _msg)
    CLAIMS = ev.Claims(STORE, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = stopped
    return CLAIMS, HOST, STORE, WORK


@app.cell
def _(WORK, ev, os):
    # ---- CODE: the authors' TiRGN repository at the pinned commit (data included) and the DGL stand-in ---------------
    FD_REPO = ev.fetch_tirgn(WORK, ev.log)
    SHIMS = ev.write_tirgn_shims(WORK, ev.FD_SHIMS)
    return FD_REPO, SHIMS


@app.cell
def _(CFG, DEVICE, FD_REPO, SHIMS, SMOKE, ev):
    # ---- PREFLIGHT: code, data, their parser, the model, one training step, history = get_history.py; before training --
    import torch as _torch
    if DEVICE != "cuda":
        if not SMOKE:
            raise RuntimeError("TiRGN needs the GPU (the authors' layers call .cuda()). Attach a GPU and run again.")
        _torch.Tensor.cuda = lambda self, *a, **k: self   # offline CPU test hook only
    for _name in CFG["datasets"]:
        ev.tirgn_preflight(FD_REPO, SHIMS, _name, ev.log, device=DEVICE)
    PREFLIGHT_OK = True
    return (PREFLIGHT_OK,)


@app.cell
def _(CFG, CLAIMS, DEVICE, FD, FD_REPO, HOST, PREFLIGHT_OK, SHIMS, STORE, ev):
    # ---- RUN: one unit per dataset; finished units are skipped; no retries ------------------------------------------
    import traceback, gc, time

    def _cogn(name, seed):
        _t0 = time.time()
        _ck = ev.PhaseCkpt(STORE, f"tirgn_{name}_seed{seed}", dict(tirgn=ev.TIRGN_COMMIT, seed=seed, n_epochs=FD["n_epochs"]),
                           every_min=FD["every_min"], log=ev.log)
        _summ, _dump = ev.run_tirgn(FD_REPO, SHIMS, name, seed, ev.log, _ck, DEVICE, n_epochs=FD["n_epochs"], dump_k=100)
        import io as _io
        _rel = f"arrays/tirgn_{name}_seed{seed}_best.npz"
        _buf = _io.BytesIO()
        ev.np.savez_compressed(_buf, epoch=ev.np.int64(_summ["best_epoch"]), **{f"test_{_k}": _v for _k, _v in _dump.items()})
        ev.atomic_write_bytes(STORE._lpath(_rel), _buf.getvalue())
        if not STORE.put(_rel):
            raise RuntimeError(f"upload of the score dump {_rel} failed")
        _res = dict(_summ, dataset=name, seed=seed, host=HOST, commit=ev.TIRGN_COMMIT, wall_h=(time.time() - _t0) / 3600,
                    score_dump=_rel)
        if not STORE.write_json(f"results/tirgn_{name}_seed{seed}.json", _res):
            raise RuntimeError("upload of the result failed")
        ev.log(f"tirgn_{name}_seed{seed}: test MRR {100 * _res['test']['filt_mrr']:.2f} (their ranking), "
               f"{100 * _res['test']['half_mrr']:.2f} (ties half), best epoch {_res['best_epoch']} ({_res['wall_h']:.1f} h this session)")

    _units = [(_n, CFG["seed"]) for _n in CFG["datasets"]]
    DONE = {}
    while True:
        _waiting = []
        for _name, _seed in _units:
            _unit = f"tirgn_{_name}_seed{_seed}"
            if _unit in DONE:
                continue
            if STORE.read_json(f"results/{_unit}.json"):
                ev.log(f"{_unit}: already done, skipped"); DONE[_unit] = True; continue
            if not CLAIMS.try_claim(_unit, 1):
                _c = CLAIMS.holder(_unit) or {}
                _age = (time.time() - _c.get("t_beat", time.time())) / 60
                ev.log(f"{_unit}: claimed by {_c.get('host', '?')} (last heartbeat {_age:.0f} min ago). If that machine "
                       f"or kernel has stopped, this one takes it over after {CLAIMS.stale / 60:.0f} min of silence "
                       f"and resumes it from its last checkpoint.")
                _waiting.append(_unit); continue
            try:
                ev.log(f"{_unit}: start on {HOST}")
                _cogn(_name, _seed)
                DONE[_unit] = True
            except Exception as _e:  # noqa: BLE001
                _tb = traceback.format_exc()
                STORE.write_json(f"results/{_unit}.error.json", dict(error=f"{type(_e).__name__}: {_e}", traceback=_tb, host=HOST))
                ev.log(f"{_unit}: FAILED: {type(_e).__name__}: {_e}\\n{_tb}")
                CLAIMS.release(_unit); STORE.put(f"logs/{HOST}.log")
                raise RuntimeError(f"{_unit} failed: {type(_e).__name__}: {_e}. The notebook stopped here; nothing else ran.") from None
            finally:
                CLAIMS.release(_unit)
                STORE.put(f"logs/{HOST}.log")
                gc.collect()
        if not _waiting:
            break
        ev.log(f"waiting for {_waiting} (held by a claim); checking again in 5 min")
        time.sleep(300)
    return (DONE,)


@app.cell
def _(CFG, DONE, STORE, ev, mo):
    # ---- REPORT -----------------------------------------------------------------------------------------------------
    # Test time-aware filtered MRR x100. TiRGN paper values as listed in the FreqDiff/NADEx comparison tables.
    OURS = {"ICEWS14": "47.61 ± 0.14", "ICEWS18": "35.23 ± 0.03", "ICEWS05-15": "53.27 ± 0.09", "YAGO": "92.09 ± 0.04", "WIKI": "83.48 ± 0.12"}
    _rows = ["| dataset | TiRGN, their ranking | TiRGN, ties counted half | Hits@1/3/10 (ties half) | best epoch (of 500) | TiRGN paper | closure learner (4 seeds) |",
             "|---|---|---|---|---|---|---|"]
    for _n in CFG["datasets"]:
        _r = STORE.read_json(f"results/tirgn_{_n}_seed{CFG['seed']}.json")
        if _r:
            _t = _r["test"]
            _rows.append(f"| {_n} | {100 * _t['filt_mrr']:.2f} | {100 * _t['half_mrr']:.2f} | {100 * _t['half_h1']:.1f} / "
                         f"{100 * _t['half_h3']:.1f} / {100 * _t['half_h10']:.1f} | {_r['best_epoch']} | "
                         f"{ev.TIRGN_PAPER.get(_n, '-')} | {OURS.get(_n, '-')} |")
        else:
            _rows.append(f"| {_n} | not run yet | | | | {ev.TIRGN_PAPER.get(_n, '-')} | {OURS.get(_n, '-')} |")
    REPORT = (f"# TiRGN reproduction, seed {CFG['seed']} (test, time-aware filtered MRR x100)\n\n" + "\n".join(_rows) + "\n")
    _p2 = STORE._lpath("reports/REPORT.md")
    ev.atomic_write_bytes(_p2, REPORT.encode())
    STORE.put("reports/REPORT.md")
    mo.md(REPORT)
    return


if __name__ == "__main__":
    app.run()
