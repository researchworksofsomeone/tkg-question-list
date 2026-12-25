# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "pandas",
#     "psutil",
#     "chess",
#     "zstandard",
#     "rdkit",
#     "huggingface_hub>=1.5",
# ]
# ///
# Witness closure on real data: what can a world model learn from watching? One notebook, no buttons.
# Domains: chess (Lichess, 9 rule systems), rivers (Caravan: CAMELS-US + CAMELS-GB), air quality (UCI Beijing,
# 12 stations) and chemistry (USPTO-MIT reactions). Every result goes to your Hugging Face Storage Bucket.
# torch must be installed with CUDA (molab GPU machines have it).

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Witness closure on real data

    **What this notebook does.** It tests the witness-closure theory (a model trained by watching can only be trusted
    where its training data contain witnesses of the same pattern) on four real benchmark domains:

    | domain | data (licence) | one item | one block | patterns G1 / G2 / G3 |
    |---|---|---|---|---|
    | chess, 9 rule systems | Lichess games (CC0) | one move: state, move, next state | one game | from-to squares / displacement / ray direction |
    | rivers | Caravan v1.6: CAMELS-US, CAMELS-GB (CC BY 4.0) | next-day streamflow of one basin | one basin-year | (basin, weather regime) / (basin cluster, regime) / regime |
    | air quality | UCI Beijing 12 stations (CC BY 4.0) | next 24 h of PM2.5 at one station | one station-week | (station, regime) / (cluster, regime) / regime |
    | chemistry | USPTO-MIT patent reactions | reactants -> major product | one reaction | reaction centre at radius 2 / 1 / 0 |

    **How to run it.** Set HF_BUCKET and HF_TOKEN in the environment;
    so just run the notebook top to bottom. There are no buttons or switches. Only the chess domain runs now (the
    paper's controlled lab); rivers, air and chemistry stay in the code but are switched off.
    It checks the bucket first and stops if it cannot write there. Then it works through the plan by itself:

    1. **data**: downloads and prepares each dataset once and shares it through the bucket;
    2. **smoke**: on real data, checks every array and analysis, measures training and evaluation speed, and writes the
       projected hours of every unit (`reports/SCOREBOARD.md`, time projection section) before the long runs;
    3. **training grid**: small model, 3 data sizes, 3 seeds per system; evaluation on every test set;
    4. **analysis**: H1 coverage formula, H2 witness regressions, H2c effective granularity, H3 coverage vs error,
       H9 error detection, each with a sweep over sizes, seeds and test sets and a rule-based diagnosis of every failure;
    5. **deletion** (H2b) and **curation** (H7) experiments; 6. the **larger model** grid.

    **Several machines.** Open this same notebook on more machines: each one takes units nobody else is running
    (claims in the bucket), so the work splits by itself. A stopped session continues where it stopped: training
    checkpoints are in the bucket and finished units are never repeated.

    **Where results go.** `hf://buckets/<your bucket>/witness_closure/`: `results/` (one json per unit, errors with
    traceback and diagnosis), `evals/` (per-item errors), `models/` (weights), `reports/` (scoreboard, per-system
    reports, failure diagnoses), `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP: environment variables before torch, packages, folders -----------------------------------------
    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import sys, time, json, socket, subprocess, importlib, importlib.util
    import marimo as mo

    def _have(mod):
        return importlib.util.find_spec(mod) is not None

    _need = {"chess": "chess", "zstandard": "zstandard", "rdkit": "rdkit", "scipy": "scipy", "pandas": "pandas",
             "psutil": "psutil", "huggingface_hub": "huggingface_hub>=1.5"}
    _missing = [spec for mod, spec in _need.items() if not _have(mod)]
    try:
        from importlib.metadata import version as _version
        if _have("huggingface_hub") and tuple(int(x) for x in _version("huggingface_hub").split(".")[:2]) < (1, 5):
            _missing.append("huggingface_hub>=1.5")
    except Exception:
        pass
    if _missing:
        print("installing", _missing, flush=True)
        _r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *_missing], capture_output=True, text=True)
        if _r.returncode != 0:
            subprocess.run(["uv", "pip", "install", "-q", "--python", sys.executable, *_missing], check=False)
        importlib.invalidate_caches()
    import torch

    WORK = os.environ.get("WC_WORK", os.path.join(os.path.expanduser("~"), "witness_closure_work"))
    os.makedirs(WORK, exist_ok=True)
    try:
        NB_DIR = str(mo.notebook_dir() or os.getcwd())
    except Exception:
        NB_DIR = os.getcwd()
    HOST = os.environ.get("WC_HOST", socket.gethostname())
    T_START = time.time()
    print(f"work folder {WORK}; host {HOST}; torch {torch.__version__}; CUDA {torch.cuda.is_available()}", flush=True)
    return HOST, NB_DIR, T_START, WORK, importlib, json, mo, os, sys, time, torch


@app.cell
def _(json, os):
    # ---- CONFIGURATION: every pre-registered number of the study. Nothing here needs changing to run. ----------
    CFG = dict(
        bucket_prefix="witness_closure",
        domains=["chess"],          # the paper now uses chess as its controlled lab; rivers/air/chemistry are off
        system_order=["chess/standard", "hydro/rivers", "air/beijing", "chem/uspto", "chess/crazyhouse", "chess/atomic",
                      "chess/chess960", "chess/antichess", "chess/kingOfTheHill", "chess/threeCheck", "chess/horde",
                      "chess/racingKings"],
        seeds=dict(S=[0, 1, 2], M=[0, 1]),
        session_hours=10_000.0, min_minutes_to_start_unit=15, idle_wait_min=45, claim_stale_min=40, max_attempts=2,
        share_data_via_bucket=True,
        disk_need_gb=dict(chess=15, hydro=45, air=1, chem=2),
        chess=dict(
            systems=["standard", "antichess", "atomic", "chess960", "crazyhouse", "horde", "kingOfTheHill",
                     "racingKings", "threeCheck"],
            n_games=dict(default=112_000, standard=335_000), holdout_frac=0.1,
            n_rand_positions=6000, n_sel_positions=4000, max_test_items=60_000,
            sizes=[100, 300, 1000, 10_000, 100_000],
            sizes_by_system=dict(standard=[100, 300, 1000, 10_000, 100_000, 300_000]),
            verdict_size=10_000, m_systems=["standard", "crazyhouse", "atomic"],
            models=dict(S=dict(d=256, L=6, heads=8, ff=4), M=dict(d=512, L=8, heads=8, ff=4)),
            train=dict(batch=512, epochs=3, min_steps=2000, max_steps=dict(S=30_000, M=30_000), lr=dict(S=5e-4, M=3e-4))),
        hydro=dict(
            subsets=["camels", "camelsgb"], pub_frac=0.25, n_clusters=12, split_seed=0,
            train_period=[(1989, 10, 1), (1999, 10, 1)], test_period=[(1999, 10, 1), (2008, 10, 1)],
            sel_period=[(1980, 10, 1), (1989, 10, 1)],
            sizes=[40, 120, 100_000], verdict_size=120, m_systems=["rivers"],
            models=dict(S=dict(hidden=128, dropout=0.3), M=dict(hidden=256, dropout=0.3)),
            train=dict(batch=256, epochs=3, min_steps=2000, max_steps=dict(S=20_000, M=20_000), lr=1e-3)),
        air=dict(
            n_heldout_stations=3, n_clusters=4, split_seed=0,
            train_period=[(2013, 3, 1), (2016, 3, 1)], test_period=[(2016, 3, 1), (2017, 3, 1)],
            sizes=[0.25, 0.5, 1.0], verdict_size=0.5, m_systems=["beijing"],
            models=dict(S=dict(hidden=64, dropout=0.3), M=dict(hidden=128, dropout=0.3)),
            train=dict(batch=256, epochs=10, min_steps=2000, max_steps=dict(S=15_000, M=15_000), lr=1e-3)),
        chem=dict(
            max_reactions={}, max_src=256, max_tgt=160, eval_batch=512, max_test_items=20_000,
            sizes=[20_000, 80_000, 1_000_000], verdict_size=80_000, m_systems=["uspto"],
            models=dict(S=dict(d=256, L=4, heads=8, ff=4), M=dict(d=512, L=6, heads=8, ff=4)),
            train=dict(batch=256, epochs=20, min_steps=4000, max_steps=dict(S=40_000, M=40_000), lr=dict(S=5e-4, M=3e-4))),
        smoke=dict(steps=dict(S=300, M=150), eval_items=dict(chess=2000, hydro=5000, air=3000, chem=500)),
        analysis=dict(alpha=0.01, h1_max_blocks=40_000, h1_orders=8, h1_tol=0.03, h2_boot=60, h2_boot_sweep=10,
                      h2_max_n=300_000, h9_boot=200, h3_rho=0.7, chess_systems_needed=7),
        deletion=dict(enabled=True, levels=["G1", "G2"], seeds=[0, 1], n_targets=20, seed=123, n_boot=2000,
                      min_test_items=dict(chess=30, hydro=50, air=30, chem=10), min_train_items=20, max_train_frac=0.01,
                      pass_ratio=dict(chess=3.0, hydro=1.25, air=1.25, chem=1.25)),
        curation=dict(enabled=True, methods=["greedy", "random"], seeds=[0, 1, 2], levels=["G1", "G2", "G3"], n_boot=1000,
                      budgets=dict(chess=[300, 1000, 3000], hydro=[150, 500, 1500], air=[40, 120, 360], chem=[5000, 20_000]),
                      candidate_size=dict(chess=100_000, hydro=100_000, air=1.0, chem=1_000_000),
                      pass_mark=dict(chess=5.0, hydro=0.05, air=0.05, chem=0.05)),
        # round 2: real-data tests of the candidate mechanisms (pre-registered rules in the library section CANDIDATE)
        candidates=dict(enabled=True, n_boot=200, min_items=300, collision_tol=0.10, collision_draws=5,
                        detect_collisions=10, holonomy_pairs=6),
        # the method: the closure learner (wins W1 and W2 pre-registered in the library section CLOSURE LEARNER)
        closure=dict(enabled=True, n_boot=500, min_collisions=3, comp_check=4000, verdict_size=dict(chess=1000),
                     w2_size=dict(chess=100)),
    )

    def _merge(a, b):
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(a.get(k), dict):
                _merge(a[k], v)
            else:
                a[k] = v

    _ov = os.environ.get("WC_CFG_OVERRIDE")  # used only by the offline tests of this notebook
    if _ov:
        _merge(CFG, json.load(open(_ov)) if os.path.exists(_ov) else json.loads(_ov))
        print("test override of CFG applied", flush=True)
    return (CFG,)


@app.cell
def _(WORK, importlib, os, sys):
    # ---- LIBRARY: data builders, models, statistics, experiment units, reports (one module, `wc`) ---------------
    # Written to WORK/code/wc_lib.py and imported, so tracebacks show real line numbers and worker processes can
    # use its functions.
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
# STATISTICS ENGINE: coverage (H1), witness regressions (H2, H2c), gap (H3), error detection (H9),
# curation (H7), deletion effects (H2b), multiple testing, and the failure diagnostics for each of them
# ======================================================================================================
from scipy import stats as _st

LEVELS = ("G1", "G2", "G3")
COUNT_BINS = (0, 1, 2, 4, 11, 101, 1001, 10 ** 12)
COUNT_BIN_NAMES = ("0", "1", "2-3", "4-10", "11-100", "101-1000", ">1000")


def holm(pvals):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (n - i) * p[j]))
        adj[j] = run
    return adj


def witness_counts(train_pat, query_pat):
    """For each query pattern id, how many training items share it. Works on int64 arrays of any size."""
    u, c = np.unique(train_pat, return_counts=True)
    idx = np.searchsorted(u, query_pat)
    idx[idx >= len(u)] = 0
    hit = u[idx] == query_pat
    return np.where(hit, c[idx], 0).astype(np.int64)


def count_bin(c):
    return np.digitize(c, COUNT_BINS[1:-1], right=False)


# --------------------------------------------------------------------------------------------- H1 coverage
def noncoverage_unbiased(k, n, m):
    """Unbiased estimate of (1-q)^m from k blocks out of n that contain the pattern (rarefaction / hypergeometric):
    C(n-k, m) / C(n, m) for m <= n. The plug-in (1-k/n)^m is biased (Jensen), most for rare patterns and large m.
    For m > n no unbiased estimate exists; the plug-in is returned there."""
    from scipy.special import gammaln
    k = np.asarray(k, float)
    if m > n:
        return (1 - k / max(n, 1)) ** m
    out = np.zeros_like(k)
    ok = (n - k) >= m
    out[ok] = np.exp(gammaln(n - k[ok] + 1) - gammaln(n - k[ok] - m + 1) - gammaln(n + 1) + gammaln(n - m + 1))
    return out


def coverage_test(blocks, test_pat, n_orders=8, seed=0, tol=0.03, max_eval_frac=0.5, split="random"):
    """blocks: list of int64 arrays (patterns of the items of one block = one game / basin-year / ...).
    test_pat: patterns of the test items (their empirical distribution is nu).
    Splits blocks into A (estimation) and B (evaluation). Predicts coverage of nested subsets of B with the
    game-level formula sum nu(p)[1-(1-q(p))^m], (1-q)^m estimated without bias from A (pre-registered; the plug-in
    estimate is reported too), and the move-level formula (w from A), and compares
    with the coverage actually reached by B in n_orders random orders. Pass mark: |error| <= tol at every
    m <= max_eval_frac * |A| (beyond that the estimate of q from A itself becomes the limit)."""
    rng = np.random.default_rng(seed)
    tu, tinv = np.unique(test_pat, return_inverse=True)
    nu = np.bincount(tinv, minlength=len(tu)).astype(float)
    nu /= nu.sum()
    dense = []
    for b in blocks:
        i = np.searchsorted(tu, b)
        i[i >= len(tu)] = 0
        keep = tu[i] == b
        dense.append(i[keep])
    nb = len(dense)
    perm = rng.permutation(nb) if split == "random" else np.arange(nb)  # "ordered": A = earlier blocks, B = later
    A, B = perm[: nb // 2], perm[nb // 2:]
    qA = np.zeros(len(tu))
    occ = np.zeros(len(tu))
    n_items_A = 0
    for j in A:
        qA[np.unique(dense[j])] += 1
        occ += np.bincount(dense[j], minlength=len(tu))
        n_items_A += len(blocks[j])
    qA /= max(len(A), 1)
    wA = occ / max(n_items_A, 1)
    mean_len = n_items_A / max(len(A), 1)
    sizes = sorted(set(int(round(x)) for x in np.geomspace(1, max(len(B), 1), 14)))
    sizes = [s for s in sizes if 1 <= s <= len(B)]
    # actual coverage of random m-subsets of B; small m get many draws (one block's coverage varies a lot)
    act, act_sd, n_draws = np.zeros(len(sizes)), np.zeros(len(sizes)), []
    for i, m in enumerate(sizes):
        d = int(max(n_orders, min(400, np.ceil(4000 / m))))
        vals = np.empty(d)
        for o in range(d):
            cov = np.zeros(len(tu), bool)
            for j in rng.choice(B, m, replace=False):
                cov[dense[j]] = True
            vals[o] = nu[cov].sum()
        act[i], act_sd[i] = vals.mean(), vals.std() / np.sqrt(d)
        n_draws.append(d)
    kA, nA = np.round(qA * len(A)), len(A)
    pred_game = np.array([(nu * (1 - noncoverage_unbiased(kA, nA, m))).sum() for m in sizes])
    pred_plugin = np.array([(nu * (1 - (1 - qA) ** m)).sum() for m in sizes])
    pred_move = np.array([(nu * (1 - (1 - wA) ** (m * mean_len))).sum() for m in sizes])
    err = pred_game - act
    lim = max_eval_frac * len(A)
    inside = np.array([m <= lim for m in sizes])
    max_err = float(np.max(np.abs(err[inside]))) if inside.any() else float("nan")
    missing_mass_A = float(nu[qA == 0].sum())
    # diagnostics: where does the error come from? decompose the error at the worst size by q-decile
    worst = int(np.argmax(np.abs(err) * inside)) if inside.any() else 0
    m = sizes[worst]
    order = rng.permutation(B)[:m]
    cov = np.zeros(len(tu), bool)
    for j in order:
        cov[dense[j]] = True
    contrib = nu * ((1 - noncoverage_unbiased(kA, nA, m)) - cov)
    qdec = np.digitize(qA, np.quantile(qA[qA > 0], np.linspace(0, 1, 11)[1:-1])) if (qA > 0).any() else np.zeros(len(qA), int)
    qdec[qA == 0] = -1
    by_dec = {("unseen_in_A" if d == -1 else f"q_decile_{d}"): float(contrib[qdec == d].sum()) for d in np.unique(qdec)}
    # clustering of patterns inside blocks: E[count | present] = l*w/q; 1 means no clustering
    present = qA > 0
    clus = float(np.average((mean_len * wA[present]) / qA[present], weights=nu[present])) if present.any() else float("nan")
    # bootstrap of the prediction over A blocks: is the error inside estimation noise?
    boot = []
    for _ in range(30):
        Ab = rng.choice(A, size=len(A), replace=True)
        qb = np.zeros(len(tu))
        for j in Ab:
            qb[np.unique(dense[j])] += 1
        boot.append([(nu * (1 - noncoverage_unbiased(qb, nA, mm))).sum() for mm in sizes])
    boot = np.array(boot)
    pred_sd = boot.std(0)
    return dict(sizes=sizes, actual=act.tolist(), actual_se=act_sd.tolist(), n_draws=n_draws, pred_game=pred_game.tolist(),
                pred_move=pred_move.tolist(), err_game=err.tolist(), err_move=(pred_move - act).tolist(),
                pred_plugin=pred_plugin.tolist(), err_plugin=(pred_plugin - act).tolist(),
                max_abs_err_plugin=float(np.max(np.abs((pred_plugin - act)[inside]))) if inside.any() else float("nan"),
                eval_limit_blocks=lim, max_abs_err=max_err, pass_=bool(max_err <= tol) if np.isfinite(max_err) else False,
                tol=tol, split=split, n_blocks=nb, n_test=int(len(test_pat)), n_test_patterns=int(len(tu)),
                missing_mass_from_A=missing_mass_A, mean_block_len=mean_len,
                diag=dict(worst_size=m, error_by_q_decile_at_worst=by_dec, within_block_clustering=clus,
                          pred_bootstrap_sd=pred_sd.tolist(),
                          error_over_bootstrap_sd=(np.abs(err) / np.maximum(pred_sd, 1e-9)).tolist()))


# --------------------------------------------------------------------------------------------- regressions
def _logit_fit(X, y, l2=1e-6, iters=100):
    """Penalised logistic regression by Newton's method with step halving: every accepted step raises the penalised
    log-likelihood, so the fit cannot oscillate or diverge to a wrong sign under (quasi-)separation."""
    n, p = X.shape
    b = np.zeros(p)
    ybar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    b[0] = np.log(ybar / (1 - ybar))

    def pll(bb):
        eta = X @ bb
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * l2 * bb @ bb)

    cur = pll(b)
    for _ in range(iters):
        eta = X @ b
        mu = 0.5 * (1 + np.tanh(0.5 * eta))           # stable logistic
        W = np.maximum(mu * (1 - mu), 1e-12)
        H = X.T @ (X * W[:, None]) + l2 * np.eye(p)
        g = X.T @ (y - mu) - l2 * b
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        while t > 1e-8:
            nb = b + t * step
            new = pll(nb)
            if new >= cur - 1e-12:
                break
            t *= 0.5
        if t <= 1e-8:
            break
        b, gain, cur = nb, new - cur, new
        if np.max(np.abs(t * step)) < 1e-8 or gain < 1e-10:
            break
    eta = X @ b
    ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    mu = 0.5 * (1 + np.tanh(0.5 * eta))
    try:
        cov = np.linalg.inv(X.T @ (X * np.maximum(mu * (1 - mu), 1e-12)[:, None]) + l2 * np.eye(p))
    except np.linalg.LinAlgError:
        cov = np.full((p, p), np.nan)
    return b, ll, cov


def _ols_fit(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    n, p = X.shape
    s2 = float(r @ r) / max(n - p, 1)
    ll = -0.5 * n * (np.log(2 * np.pi * max(float(r @ r) / n, 1e-300)) + 1)
    try:
        cov = s2 * np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        cov = np.full((p, p), np.nan)
    return b, ll, cov


def _fit(X, y, binary):
    return _logit_fit(X, y) if binary else _ols_fit(X, y)


def _std(Z):
    mu = Z.mean(0)
    sd = Z.std(0)
    sd[sd == 0] = 1
    return (Z - mu) / sd


def witness_glm(y, counts, controls, clusters, binary, levels=LEVELS, max_n=300_000, n_boot=60, seed=0,
                strata=None, alpha=0.01, min_events=30):
    """H2 / H2c. y: error (0/1 if binary, else a continuous error such as log normalised error).
    counts: (n, K) witness counts per level. controls: (n, c) numeric (already one-hot). clusters: (n,) block ids.
    Returns the likelihood-ratio test of all witness terms over controls, drop-one tests, single-level AIC
    (effective granularity), cluster-bootstrap CIs, and diagnostics."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    n0 = len(y)
    idx = np.arange(n0)
    if n0 > max_n:
        idx = np.sort(rng.choice(n0, max_n, replace=False))
    y, C = y[idx], np.log1p(np.asarray(counts, float)[idx])
    Z = np.asarray(controls, float)[idx] if controls is not None and np.size(controls) else np.zeros((len(y), 0))
    cl = np.asarray(clusters)[idx]
    keep_ctrl = Z.std(0) > 0 if Z.shape[1] else np.zeros(0, bool)
    Z = _std(Z[:, keep_ctrl]) if Z.shape[1] else Z
    var_ok = C.std(0) > 0
    dropped_const = [levels[k] for k in range(C.shape[1]) if not var_ok[k]]
    all_levels = tuple(levels)
    n_err = int(y.sum()) if binary else None
    if binary and min(n_err, len(y) - n_err) < min_events:
        return dict(n=int(len(y)), n_total=int(n0), binary=True, mean_err=float(y.mean()), pass_=False, p_all=None,
                    effective_level=None, n_errors=n_err, alpha=alpha,
                    skipped=f"too few errors to fit a regression ({n_err} errors; need {min_events})")
    levels = tuple(levels[k] for k in range(C.shape[1]) if var_ok[k])
    if not levels:
        return dict(n=int(len(y)), n_total=int(n0), binary=bool(binary), mean_err=float(y.mean()), pass_=False,
                    p_all=float("nan"), effective_level=None, skipped="every witness-count column is constant",
                    dropped_constant_levels=dropped_const, alpha=alpha)
    C = C[:, var_ok]
    Cs = (C - C.mean(0)) / C.std(0)
    one = np.ones((len(y), 1))
    X0 = np.hstack([one, Z])
    X1 = np.hstack([X0, Cs])
    b0, ll0, _ = _fit(X0, y, binary)
    b1, ll1, cov1 = _fit(X1, y, binary)
    K = Cs.shape[1]
    lr = 2 * (ll1 - ll0)
    p_all = float(_st.chi2.sf(max(lr, 0), K))
    coefs = b1[-K:]
    se = np.sqrt(np.clip(np.diag(cov1)[-K:], 0, None))
    drop = {}
    for k in range(K):
        Xd = np.hstack([X0, np.delete(Cs, k, axis=1)])
        _, lld, _ = _fit(Xd, y, binary)
        drop[levels[k]] = float(_st.chi2.sf(max(2 * (ll1 - lld), 0), 1))
    aic = {}
    for k in range(K):
        Xs = np.hstack([X0, Cs[:, [k]]])
        _, lls, _ = _fit(Xs, y, binary)
        aic[levels[k]] = float(2 * Xs.shape[1] - 2 * lls)
    aic0 = float(2 * X0.shape[1] - 2 * ll0)
    eff = min(aic, key=aic.get)
    # cluster bootstrap of the witness coefficients
    ucl, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ucl))]
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ucl), len(ucl))
        ii = np.concatenate([members[g] for g in pick])
        if len(ii) > 4 * max_n:
            ii = rng.choice(ii, 4 * max_n, replace=False)
        try:
            bb, _, _ = _fit(X1[ii], y[ii], binary)
            boots.append(bb[-K:])
        except Exception:  # noqa: BLE001
            pass
    boots = np.array(boots) if boots else np.full((1, K), np.nan)
    ci = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    # ---- diagnostics
    raw_counts = np.asarray(counts)[idx][:, var_ok]
    curve = {}
    for k in range(K):
        bins = count_bin(raw_counts[:, k])
        curve[levels[k]] = {COUNT_BIN_NAMES[b]: dict(n=int((bins == b).sum()), mean_err=float(y[bins == b].mean()))
                            for b in range(len(COUNT_BIN_NAMES)) if (bins == b).sum() > 0}
    corr = np.corrcoef(C.T) if K > 1 else np.ones((1, 1))
    try:
        vif = np.diag(np.linalg.inv(np.corrcoef(np.hstack([Z, C]).T)))[-K:] if Z.shape[1] else np.diag(np.linalg.inv(corr))
    except np.linalg.LinAlgError:
        vif = np.full(K, np.nan)
    mde = 3.42 * se  # minimal effect detectable at p<0.01 with 80% power (two-sided z), per level
    eff_k = list(levels).index(eff)
    inside = raw_counts[:, eff_k] > 0
    in_out = dict(err_inside_closure=float(y[inside].mean()) if inside.any() else None,
                  err_outside_closure=float(y[~inside].mean()) if (~inside).any() else None,
                  share_outside=float((~inside).mean()))
    if binary:
        pr2 = 1 - ll1 / ll0 if ll0 != 0 else float("nan")
    else:
        pr2 = 1 - np.exp(2 * (ll0 - ll1) / len(y))
    strat = {}
    if strata is not None:
        s = np.asarray(strata)[idx]
        for v in np.unique(s):
            m = s == v
            if m.sum() < 200 or y[m].std() == 0:
                continue
            try:
                _, l0, _ = _fit(X0[m], y[m], binary)
                bb, l1, _ = _fit(X1[m], y[m], binary)
                strat[str(v)] = dict(n=int(m.sum()), p=float(_st.chi2.sf(max(2 * (l1 - l0), 0), K)),
                                     coefs=dict(zip(levels, map(float, bb[-K:]))), mean_err=float(y[m].mean()))
            except Exception:  # noqa: BLE001
                pass
    return dict(n=int(len(y)), n_total=int(n0), binary=bool(binary), mean_err=float(y.mean()), lr=float(lr),
                p_all=p_all, pass_=bool(p_all < alpha), alpha=alpha,
                coefs=dict(zip(levels, map(float, coefs))), se=dict(zip(levels, map(float, se))),
                ci95=dict(zip(levels, [[float(ci[0, k]), float(ci[1, k])] for k in range(K)])),
                drop_one_p=drop, aic=aic, aic_controls_only=aic0, effective_level=eff,
                dropped_constant_levels=dropped_const, levels_tested=list(levels), all_levels=list(all_levels),
                diag=dict(curve_by_count_bin=curve, log_count_corr=corr.tolist(), vif=list(map(float, vif)),
                          min_detectable_coef=dict(zip(levels, map(float, mde))), pseudo_r2_gain=float(pr2),
                          closure_split=in_out, strata=strat, n_clusters=int(len(ucl)),
                          n_boot_ok=int(np.isfinite(boots).all(1).sum())))


def spearman_boot(x, y, n_boot=1000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return dict(rho=float("nan"), ci95=[None, None], n=int(len(x)))
    rho = float(_st.spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            bs.append(_st.spearmanr(x[i], y[i]).statistic)
    return dict(rho=rho, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else [None, None],
                n=int(len(x)), p=float(_st.spearmanr(x, y).pvalue))


def auroc(score, label):
    """P(score of a random positive > score of a random negative), ties count half. label 1 = error."""
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _st.rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_compare(scores, label, clusters, n_boot=200, seed=0, max_n=400_000):
    """AUROC of each score for detecting errors, with cluster-bootstrap CIs and CIs of the difference
    between 'witness' and every other score."""
    rng = np.random.default_rng(seed)
    label = np.asarray(label, bool)
    idx = np.arange(len(label))
    if len(idx) > max_n:
        idx = rng.choice(len(idx), max_n, replace=False)
    lab = label[idx]
    cl = np.asarray(clusters)[idx]
    sc = {k: np.asarray(v, float)[idx] for k, v in scores.items()}
    base = {k: auroc(v, lab) for k, v in sc.items()}
    ucl, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ucl))]
    bs = {k: [] for k in sc}
    for _ in range(n_boot):
        ii = np.concatenate([members[g] for g in rng.integers(0, len(ucl), len(ucl))])
        for k, v in sc.items():
            bs[k].append(auroc(v[ii], lab[ii]))
    out = dict(auroc=base, ci95={k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in bs.items()},
               n=int(len(lab)), error_rate=float(lab.mean()))
    if "witness" in sc:
        w = np.array(bs["witness"])
        out["diff_vs_witness"] = {k: dict(mean=float(np.nanmean(w - np.array(v))),
                                          ci95=[float(np.nanpercentile(w - np.array(v), 2.5)),
                                                float(np.nanpercentile(w - np.array(v), 97.5))])
                                  for k, v in bs.items() if k != "witness"}
    return out


# --------------------------------------------------------------------------------------------- curation (R6)
def greedy_curation(block_sets, nu_dense, budget, seed=0):
    """Lazy greedy maximisation of sum_p nu(p) * 1[p covered] over blocks. block_sets: list of dense int arrays
    (unique pattern ids per block, already restricted to patterns with nu>0). Returns chosen block indices in
    order and the objective after each pick. Guarantee (R6): >= (1-1/e) of the optimum for every prefix."""
    import heapq
    nu = np.asarray(nu_dense, float)
    covered = np.zeros(len(nu), bool)
    heap = [(-float(nu[s].sum()), i) for i, s in enumerate(block_sets)]
    rng = random.Random(seed)
    rng.shuffle(heap)  # random tie-breaking
    heapq.heapify(heap)
    chosen, obj, total = [], [], 0.0
    while heap and len(chosen) < budget:
        negg, i = heapq.heappop(heap)
        s = block_sets[i]
        g = float(nu[s[~covered[s]]].sum())
        if heap and g < -heap[0][0] - 1e-15:
            heapq.heappush(heap, (-g, i))
            continue
        chosen.append(i)
        covered[s] = True
        total += g
        obj.append(total)
    return chosen, obj


def dense_sets(blocks, ref_patterns):
    """Map each block's patterns to dense ids of ref_patterns (sorted unique); drop patterns not in ref."""
    out = []
    for b in blocks:
        i = np.searchsorted(ref_patterns, b)
        i[i >= len(ref_patterns)] = 0
        out.append(np.unique(i[ref_patterns[i] == b]))
    return out


def coverage_of(block_sets, nu_dense, chosen):
    cov = np.zeros(len(nu_dense), bool)
    for i in chosen:
        cov[block_sets[i]] = True
    return float(np.asarray(nu_dense)[cov].sum())


# --------------------------------------------------------------------------------------------- effects
def effect_with_ci(a, b, clusters_a=None, clusters_b=None, n_boot=500, seed=0, ratio=True):
    """Mean of a vs mean of b (e.g. error after deletion vs before) with bootstrap CI (by cluster if given)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)

    def resample(x, cl):
        if cl is None:
            return x[rng.integers(0, len(x), len(x))]
        u, inv = np.unique(cl, return_inverse=True)
        mem = [np.where(inv == g)[0] for g in range(len(u))]
        return x[np.concatenate([mem[g] for g in rng.integers(0, len(u), len(u))])]

    ma, mb = float(a.mean()), float(b.mean())
    bs = []
    for _ in range(n_boot):
        ra, rb = resample(a, clusters_a).mean(), resample(b, clusters_b).mean()
        bs.append(ra / rb if ratio and rb > 0 else ra - rb)
    est = ma / mb if ratio and mb > 0 else ma - mb
    return dict(a=ma, b=mb, est=float(est), kind="ratio" if ratio else "difference",
                ci95=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], n_a=int(len(a)), n_b=int(len(b)))


# --------------------------------------------------------------------------------------------- reports
def md_table(rows, cols):
    if not rows:
        return "_(no rows)_\n"
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        out += "| " + " | ".join(_fmt(r.get(c, "")) for c in cols) + " |\n"
    return out


def _fmt(v):
    if isinstance(v, float):
        if not np.isfinite(v):
            return "n/a"
        return f"{v:.4g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


# ======================================================================================================
# DOMAIN 1: CHESS (Lichess, CC0) - the exact-law microscope. Standard chess and 8 variants.
# Item = one move (s, a, s'). Block = one game. Patterns G1 square / G2 displacement / G3 ray (colour-mirrored).
# ======================================================================================================
import chess
import chess.pgn
import chess.variant

CHESS_SYSTEMS = ("standard", "antichess", "atomic", "chess960", "crazyhouse", "horde", "kingOfTheHill",
                 "racingKings", "threeCheck")
_PGN_VARIANT_NAME = {"standard": "Standard", "antichess": "Antichess", "atomic": "Atomic", "chess960": "Chess960",
                     "crazyhouse": "Crazyhouse", "horde": "Horde", "kingOfTheHill": "King of the Hill",
                     "racingKings": "Racing Kings", "threeCheck": "Three-check"}
N_STATE = 82          # 64 squares + 18 extra tokens
STATE_VOCAB = 16
PIECE_CTRL = 7        # one-hot piece type (6) + drop


def lichess_month_urls(system, max_months=24):
    """Newest-first monthly dump URLs from <system>/list.txt (the standard list exists too)."""
    lst = f"https://database.lichess.org/{system}/list.txt"
    with open_url_stream(lst) as r:
        urls = [u.strip() for u in r.read().decode().splitlines() if u.strip().endswith(".pgn.zst")]
    urls.sort(reverse=True)
    return urls[:max_months]


def iter_pgn_texts(url, max_games, log_every=50_000):
    """Stream a .pgn.zst over HTTP, decompressing on the fly; yields one game's PGN text at a time.
    Only the bytes needed for max_games are downloaded (the standard monthly file is ~30 GB; we never store it)."""
    import zstandard
    n = 0
    with open_url_stream(url) as raw:
        rd = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8", errors="replace")
        buf = []
        seen_moves = False
        for line in rd:
            if line.startswith("[Event ") and seen_moves:
                yield "".join(buf)
                n += 1
                if n % log_every == 0:
                    log(f"    streamed {n:,} games from {os.path.basename(url)}")
                if n >= max_games:
                    return
                buf, seen_moves = [], False
            buf.append(line)
            if line.strip() and not line.startswith("["):
                seen_moves = True
        if buf and seen_moves and n < max_games:
            yield "".join(buf)


def encode_state(b):
    t = np.zeros(N_STATE, np.uint8)
    for sq, p in b.piece_map().items():
        t[sq] = p.piece_type + (6 if p.color == chess.BLACK else 0)
    t[64] = 1 if b.turn == chess.WHITE else 0
    cr = b.castling_rights
    t[65] = bool(cr & chess.BB_H1)
    t[66] = bool(cr & chess.BB_A1)
    t[67] = bool(cr & chess.BB_H8)
    t[68] = bool(cr & chess.BB_A8)
    t[69] = (chess.square_file(b.ep_square) + 1) if b.ep_square is not None else 0
    pockets = getattr(b, "pockets", None)
    if pockets is not None:
        for i, pt in enumerate((chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)):
            t[70 + i] = min(pockets[chess.WHITE].count(pt), 15)
            t[75 + i] = min(pockets[chess.BLACK].count(pt), 15)
    rc = getattr(b, "remaining_checks", None)
    if rc is not None:
        t[80] = min(rc[chess.WHITE], 15)
        t[81] = min(rc[chess.BLACK], 15)
    return t


def encode_move(m):
    if m.drop:
        return (64, m.to_square, m.drop)
    return (m.from_square, m.to_square, m.promotion or 0)


def move_patterns(b, m):
    """(G1, G2, G3) hashes and control values. Colour mirroring: Black's moves are seen from Black's side."""
    col = b.turn
    if m.drop:
        to = m.to_square if col else chess.square_mirror(m.to_square)
        g1 = ("drop", m.drop, to)
        g2 = ("drop", m.drop, chess.square_rank(to))   # translation along a rank; rank matters for pawns
        g3 = ("drop", m.drop)
        ctrl = (6, 0, 0, 0, 0, 0)
        return h64(g1), h64(g2), h64(g3), ctrl
    p = b.piece_at(m.from_square)
    pt = p.piece_type if p else 0
    fs, ts = m.from_square, m.to_square
    if not col:
        fs, ts = chess.square_mirror(fs), chess.square_mirror(ts)
    fx, fy, tx, ty = chess.square_file(fs), chess.square_rank(fs), chess.square_file(ts), chess.square_rank(ts)
    dx, dy = tx - fx, ty - fy
    cap = b.is_capture(m)
    ep = b.is_en_passant(m)
    cas = b.is_castling(m)
    promo = m.promotion or 0
    g = max(abs(dx), abs(dy))
    ux, uy = (dx // g if g else 0), (dy // g if g else 0)
    g1 = (pt, fs, ts, promo, cap, ep, cas)
    g2 = (pt, dx, dy, promo, cap, ep, cas)
    g3 = (pt, ux, uy, promo != 0, cap, ep, cas)
    path = len(chess.SquareSet.between(m.from_square, m.to_square))
    ctrl = (pt - 1, g, path, int(cap), int(cas) * 1 + int(ep) * 2 + int(promo != 0) * 4, 0)
    return h64(g1), h64(g2), h64(g3), ctrl


def _items_from_board_move(b, m):
    s = encode_state(b)
    a = encode_move(m)
    g1, g2, g3, ctrl = move_patterns(b, m)
    npieces = len(b.piece_map())
    b.push(m)
    s2 = encode_state(b)
    return s, a, s2, (g1, g2, g3), ctrl[:5] + (npieces,)


def parse_game_texts(texts):
    """Worker: list of PGN texts -> arrays (games with parsing errors are skipped and counted)."""
    S, A, S2, P, C, G, PLY = [], [], [], [], [], [], []
    bad = 0
    for gi, txt in texts:
        try:
            game = chess.pgn.read_game(io.StringIO(txt))
            if game is None or game.errors:
                bad += 1
                continue
            b = game.board()
            for ply, m in enumerate(game.mainline_moves()):
                s, a, s2, pat, ctrl = _items_from_board_move(b, m)
                S.append(s); A.append(a); S2.append(s2); P.append(pat); C.append(ctrl); G.append(gi); PLY.append(ply)
        except Exception:  # noqa: BLE001
            bad += 1
    if not S:
        return None, bad
    return dict(S=np.array(S, np.uint8), A=np.array(A, np.uint8), S2=np.array(S2, np.uint8),
                pat=np.array(P, np.int64), ctrl=np.array(C, np.int16), block=np.array(G, np.int64),
                ply=np.array(PLY, np.int16)), bad


def random_play_items(system, n_positions, seed, moves_per_pos=8, min_ply=4, max_ply=80):
    """The off-distribution world: legal moves (chosen uniformly) from positions reached by random legal play."""
    rng = random.Random(seed)
    out = []
    VB = chess.variant.find_variant(_PGN_VARIANT_NAME[system]) if system not in ("standard", "chess960") else None
    for i in range(n_positions):
        if system == "chess960":
            b = chess.Board.from_chess960_pos(rng.randrange(960))
        elif VB is not None:
            b = VB()
        else:
            b = chess.Board()
        target = rng.randint(min_ply, max_ply)
        ok = True
        for _ in range(target):
            if b.is_game_over() or b.is_variant_end():
                ok = False
                break
            b.push(rng.choice(list(b.legal_moves)))
        if not ok or b.is_game_over() or b.is_variant_end():
            continue
        legal = list(b.legal_moves)
        for m in rng.sample(legal, min(moves_per_pos, len(legal))):
            bb = b.copy(stack=False)
            out.append((i,) + _items_from_board_move(bb, m))
    if not out:
        return None
    return dict(S=np.array([o[1] for o in out], np.uint8), A=np.array([o[2] for o in out], np.uint8),
                S2=np.array([o[3] for o in out], np.uint8), pat=np.array([o[4] for o in out], np.int64),
                ctrl=np.array([o[5] for o in out], np.int16), block=np.array([o[0] for o in out], np.int64),
                ply=np.zeros(len(out), np.int16))


def _concat(parts):
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def merge_shards(files, folder):
    """Concatenate npz shards into one .npy per array, written through memory maps (low RAM)."""
    os.makedirs(folder, exist_ok=True)
    if not files:
        return
    with np.load(files[0]) as z0:
        keys = list(z0.keys())
        meta = {k: (z0[k].dtype, z0[k].shape[1:]) for k in keys}
    lens = []
    for f in files:
        with np.load(f) as z:
            lens.append(len(z[keys[0]]))
    N = int(sum(lens))
    outs = {k: np.lib.format.open_memmap(os.path.join(folder, f"{k}.npy"), mode="w+", dtype=meta[k][0],
                                         shape=(N,) + tuple(meta[k][1])) for k in keys}
    o = 0
    for f, n in zip(files, lens):
        with np.load(f) as z:
            for k in keys:
                outs[k][o:o + n] = z[k]
        o += n
    for v in outs.values():
        v.flush()
    del outs


def save_arrays(d, folder):
    os.makedirs(folder, exist_ok=True)
    for k, v in d.items():
        np.save(os.path.join(folder, f"{k}.npy"), v)


def load_arrays(folder, mmap=True):
    out = {}
    for f in sorted(os.listdir(folder)):
        if f.endswith(".npy"):
            out[f[:-4]] = np.load(os.path.join(folder, f), mmap_mode="r" if mmap else None)
    return out


def build_chess_system(ctx, system, n_games, n_rand_positions, n_sel_positions, holdout_frac, workers):
    """Downloads (streams) Lichess games of one rule system, parses them in parallel, and writes
    data/chess/<system>/{pool,test_human,test_rand,sel}/*.npy . Returns a summary dict."""
    import multiprocessing as mp
    t0 = time.time()
    root = os.path.join(ctx.work, "data", "chess", system)
    urls = lichess_month_urls(system)
    log(f"  chess/{system}: {len(urls)} monthly dumps listed; streaming up to {n_games:,} games")
    texts, gi = [], 0
    for url in urls:
        for txt in iter_pgn_texts(url, n_games - gi):
            texts.append((gi, txt))
            gi += 1
        if gi >= n_games:
            break
    if gi < max(50, n_games // 20):
        raise RuntimeError(f"only {gi} games found for {system}; check the Lichess URLs in the log above")
    t_dl = time.time() - t0
    chunks = [texts[i:i + 500] for i in range(0, len(texts), 500)]
    del texts
    shard_dir = os.path.join(root, "_shards")
    shutil.rmtree(shard_dir, ignore_errors=True)
    os.makedirs(shard_dir)
    n_hold = int(round(holdout_frac * gi))
    cut = gi - n_hold
    shards, bad, n_items = [], 0, 0

    def _keep(d):
        nonlocal n_items
        k = len(shards)
        for split, mask in (("pool", d["block"] < cut), ("test_human", d["block"] >= cut)):
            if mask.any():
                np.savez(os.path.join(shard_dir, f"{k:05d}_{split}.npz"), **{a: v[mask] for a, v in d.items()})
        shards.append(k)
        n_items += len(d["block"])

    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            for d, nb in pool.imap(parse_game_texts, chunks, chunksize=1):
                bad += nb
                if d is not None:
                    _keep(d)
    else:
        for c in chunks:
            d, nb = parse_game_texts(c)
            bad += nb
            if d is not None:
                _keep(d)
    del chunks
    trim_ram()
    for split in ("pool", "test_human"):
        files = sorted(f for f in os.listdir(shard_dir) if f.endswith(f"_{split}.npz"))
        merge_shards([os.path.join(shard_dir, f) for f in files], os.path.join(root, split))
    shutil.rmtree(shard_dir, ignore_errors=True)
    rnd = random_play_items(system, n_rand_positions, seed=1000 + CHESS_SYSTEMS.index(system))
    save_arrays(rnd, os.path.join(root, "test_rand"))
    sel = random_play_items(system, n_sel_positions, seed=5000 + CHESS_SYSTEMS.index(system))
    save_arrays(sel, os.path.join(root, "sel"))
    t_all = time.time() - t0
    return dict(system=system, games=gi, games_pool=cut, games_test=n_hold, bad_games=bad, items=n_items,
                rand_items=int(len(rnd["block"])), sel_items=int(len(sel["block"])),
                seconds_stream=t_dl, seconds_total=t_all, games_per_s=gi / max(t_all, 1e-9),
                urls_used=urls[:3], disk_gb=dir_size_gb(root))


# ======================================================================================================
# DOMAINS 2 and 3: ENVIRONMENT. Rivers (Caravan: CAMELS-US + CAMELS-GB, daily rainfall-runoff) and air
# (Beijing 12-station hourly PM2.5). Item = one forecast (unit u, time t). Pattern = the weather regime of the
# inputs at t, at three granularities: G1 (this unit, regime), G2 (this unit's cluster, regime), G3 (regime).
# ======================================================================================================
import csv as _csv

CARAVAN_CSV_URL = "https://zenodo.org/records/15530022/files/Caravan-csv.tar.gz?download=1"
BEIJING_URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
HYDRO_DYN_WANT = ("total_precipitation_sum", "temperature_2m_mean", "temperature_2m_min", "temperature_2m_max",
                  "potential_evaporation_sum", "surface_net_solar_radiation_mean", "snow_depth_water_equivalent_mean",
                  "dewpoint_temperature_2m_mean", "surface_pressure_mean", "u_component_of_wind_10m_mean",
                  "v_component_of_wind_10m_mean", "volumetric_soil_water_layer_1_mean")
HYDRO_STATIC_WANT = ("p_mean", "pet_mean", "aridity", "frac_snow", "moisture_index", "seasonality", "high_prec_freq",
                     "high_prec_dur", "low_prec_freq", "low_prec_dur")


def _kmeans(X, k, seed=0, iters=100):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    return C


def _assign(X, C):
    return ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)


# ----------------------------------------------------------------------------------------------- rivers
def build_caravan(ctx, subsets=("camels", "camelsgb")):
    """Downloads Caravan-csv.tar.gz once (29 GB, resumable), keeps only the requested subsets as compact
    float32 arrays (data/hydro/caravan_<subset>.npz, a few hundred MB each), then deletes the archive."""
    import pandas as pd
    t0 = time.time()
    root = os.path.join(ctx.work, "data", "hydro")
    os.makedirs(root, exist_ok=True)
    targets = {s: os.path.join(root, f"caravan_{s}.npz") for s in subsets}
    if all(os.path.exists(p) for p in targets.values()):
        return dict(cached=True)
    tgz = os.path.join(ctx.work, "downloads", "Caravan-csv.tar.gz")
    need = ctx.cfg["disk_need_gb"]["hydro"]
    if disk_free_gb(ctx.work) < need and not os.path.exists(tgz):
        raise RuntimeError(f"need ~{need} GB free disk for the Caravan archive, have {disk_free_gb(ctx.work):.0f} GB")
    download(CARAVAN_CSV_URL, tgz, expect_min_bytes=1 << 30)
    ts = {s: {} for s in subsets}
    cols_of = {}
    attrs = {s: [] for s in subsets}
    with tarfile.open(tgz, "r|gz") as tar:
        for mem in tar:
            if not mem.isfile():
                continue
            name = "/" + mem.name.lstrip("./")
            for s in subsets:
                if f"/timeseries/csv/{s}/" in name and name.endswith(".csv"):
                    df = pd.read_csv(io.BytesIO(tar.extractfile(mem).read()))
                    gid = os.path.basename(name)[:-4]
                    if s not in cols_of:
                        cols_of[s] = list(df.columns)
                    keep = [c for c in HYDRO_DYN_WANT if c in df.columns]
                    ts[s][gid] = (df["date"].astype(str).to_numpy(), df[keep].to_numpy(np.float32),
                                  df["streamflow"].to_numpy(np.float32) if "streamflow" in df.columns
                                  else np.full(len(df), np.nan, np.float32), keep)
                    del df
                elif f"/attributes/{s}/" in name and name.endswith(".csv"):
                    attrs[s].append(pd.read_csv(io.BytesIO(tar.extractfile(mem).read())))
    summary = {}
    for s in subsets:
        if not ts[s]:
            raise RuntimeError(f"no time series for subset {s} found in the archive")
        gids = sorted(ts[s])
        cols0 = cols_of[s]
        dyn_cols = [c for c in HYDRO_DYN_WANT if c in cols0]
        missing = [c for c in ("total_precipitation_sum", "temperature_2m_mean", "streamflow") if c not in cols0]
        if missing:
            raise RuntimeError(f"Caravan columns missing {missing}; available: {cols0}")
        gids = [g for g in gids if ts[s][g][3] == dyn_cols]   # basins with the full column set
        dates = sorted(set().union(*[set(ts[s][g][0]) for g in gids]))
        dix = {d: i for i, d in enumerate(dates)}
        U, T = len(gids), len(dates)
        dyn = np.full((U, T, len(dyn_cols)), np.nan, np.float32)
        q = np.full((U, T), np.nan, np.float32)
        for u, g in enumerate(gids):
            dd, xx, qq, _ = ts[s][g]
            ii = np.array([dix[d] for d in dd])
            dyn[u, ii] = xx
            q[u, ii] = qq
        A = None
        for a in attrs[s]:
            if "gauge_id" not in a.columns:
                continue
            A = a if A is None else A.merge(a, on="gauge_id", how="outer")
        static_cols = [c for c in HYDRO_STATIC_WANT if A is not None and c in A.columns]
        st = np.full((U, len(static_cols)), np.nan, np.float32)
        if A is not None and static_cols:
            A = A.set_index(A["gauge_id"].astype(str))
            for u, g in enumerate(gids):
                if g in A.index:
                    st[u] = A.loc[g, static_cols].to_numpy(np.float32)
        np.savez(targets[s], dyn=dyn, q=q, static=st, gauge=np.array(gids), dates=np.array(dates),
                 dyn_cols=np.array(dyn_cols), static_cols=np.array(static_cols))
        summary[s] = dict(basins=U, days=T, dyn_cols=dyn_cols, static_cols=static_cols, first=dates[0], last=dates[-1],
                          mb=os.path.getsize(targets[s]) / 1e6, q_missing_frac=float(np.isnan(q).mean()))
        del dyn, q
        ts[s] = None
        trim_ram()
    os.remove(tgz)
    summary["seconds"] = time.time() - t0
    return summary


# ----------------------------------------------------------------------------------------------- air
def build_beijing(ctx):
    """UCI 501 (CC BY 4.0): 12 stations, hourly, 2013-03-01 .. 2017-02-28 -> data/air/beijing.npz."""
    root = os.path.join(ctx.work, "data", "air")
    out = os.path.join(root, "beijing.npz")
    if os.path.exists(out):
        return dict(cached=True)
    z = download(BEIJING_URL, os.path.join(ctx.work, "downloads", "beijing.zip"), expect_min_bytes=1 << 20)
    tables = {}

    def _read_zip(zf):
        for nm in zf.namelist():
            if nm.endswith(".zip"):
                with zf.open(nm) as f:
                    _read_zip(zipfile.ZipFile(io.BytesIO(f.read())))
            elif nm.endswith(".csv") and "PRSA_Data_" in nm:
                with zf.open(nm) as f:
                    rows = list(_csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))
                tables[rows[0]["station"]] = rows

    with zipfile.ZipFile(z) as zf:
        _read_zip(zf)
    if len(tables) < 10:
        raise RuntimeError(f"expected 12 station files in the UCI archive, found {len(tables)}")
    stations = sorted(tables)
    num = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    T = len(tables[stations[0]])
    X = np.full((len(stations), T, len(num) + 2), np.nan, np.float32)
    stamp = []
    for u, s in enumerate(stations):
        rows = tables[s]
        for t, r in enumerate(rows[:T]):
            for j, c in enumerate(num):
                v = r.get(c, "NA")
                X[u, t, j] = float(v) if v not in ("NA", "", None) else np.nan
            wd = r.get("wd", "NA")
            if wd in dirs:
                ang = dirs.index(wd) * np.pi / 8
                X[u, t, len(num)] = np.sin(ang)
                X[u, t, len(num) + 1] = np.cos(ang)
            if u == 0:
                stamp.append((int(r["year"]), int(r["month"]), int(r["day"]), int(r["hour"])))
    # short gaps (<= 6 h) are interpolated linearly; longer gaps stay NaN and their windows are skipped
    for u in range(X.shape[0]):
        for j in range(X.shape[2]):
            x = X[u, :, j]
            nan = np.isnan(x)
            if nan.all() or not nan.any():
                continue
            idx = np.arange(len(x))
            run_start = np.where(nan & ~np.r_[False, nan[:-1]])[0]
            run_end = np.where(nan & ~np.r_[nan[1:], False])[0]
            fill = np.interp(idx, idx[~nan], x[~nan])
            for a, b in zip(run_start, run_end):
                if b - a + 1 <= 6 and a > 0 and b < len(x) - 1:
                    x[a:b + 1] = fill[a:b + 1]
            X[u, :, j] = x
    np.savez(out, X=X, stations=np.array(stations), cols=np.array(num + ["wd_sin", "wd_cos"]), stamp=np.array(stamp, np.int16))
    return dict(stations=stations, hours=T, nan_frac_pm25=float(np.isnan(X[:, :, 0]).mean()))


# ----------------------------------------------------------------------------------------------- items
class TSData:
    """Common container for the two environmental domains. dyn: (U, T, F) inputs; tgt: (U, T) target series;
    static: (U, S); dates: per-time (year, month, day[, hour]); items are (u, t) pairs."""

    def __init__(self, name, dyn, tgt, static, times, unit_names, L, H, step):
        self.name, self.dyn, self.tgt, self.static, self.times = name, dyn, tgt, static, times
        self.units, self.L, self.H, self.step = unit_names, L, H, step


def load_hydro(ctx, subset):
    z = np.load(os.path.join(ctx.work, "data", "hydro", f"caravan_{subset}.npz"), allow_pickle=False)
    dates = z["dates"].astype(str)
    ymd = np.array([[int(d[:4]), int(d[5:7]), int(d[8:10])] for d in dates], np.int32)
    return TSData(f"hydro_{subset}", z["dyn"], z["q"], z["static"], ymd, z["gauge"].astype(str), L=365, H=1, step=1), \
        list(z["dyn_cols"].astype(str)), list(z["static_cols"].astype(str))


def load_air(ctx):
    z = np.load(os.path.join(ctx.work, "data", "air", "beijing.npz"))
    X = z["X"]
    stamp = z["stamp"].astype(np.int32)
    tgt = np.log1p(np.clip(X[:, :, 0], 0, None))
    static = np.zeros((X.shape[0], 0), np.float32)
    return TSData("air_beijing", X, tgt, static, stamp, z["stations"].astype(str), L=48, H=24, step=3), list(z["cols"].astype(str))


def valid_items(D, units, t_lo, t_hi, need_target=True):
    """All (u, t) with a complete input window ending at t, t in [t_lo, t_hi), stepping by D.step, and
    (if need_target) a complete target. Returns int32 array (n, 2)."""
    out = []
    for u in units:
        x = D.dyn[u]
        bad = np.isnan(x).any(1).astype(np.int32)
        cs = np.concatenate([[0], np.cumsum(bad)])
        ts = np.arange(max(t_lo, D.L - 1), min(t_hi, D.dyn.shape[1] - D.H), D.step)
        ok = (cs[ts + 1] - cs[ts + 1 - D.L]) == 0
        if need_target:
            if D.H == 1:
                ok &= np.isfinite(D.tgt[u, ts])
            else:
                tb = np.isnan(D.tgt[u]).astype(np.int32)
                ct = np.concatenate([[0], np.cumsum(tb)])
                ok &= (ct[ts + 1 + D.H] - ct[ts + 1]) == 0
        ts = ts[ok]
        out.append(np.stack([np.full(len(ts), u, np.int32), ts.astype(np.int32)], 1))
    return np.concatenate(out) if out else np.zeros((0, 2), np.int32)


def time_index(D, y0, m0, d0):
    t = D.times
    key = t[:, 0] * 10000 + t[:, 1] * 100 + t[:, 2]
    return int(np.searchsorted(key, y0 * 10000 + m0 * 100 + d0))


def hydro_regime(D, items, cols, thr):
    """Regime of each item from its inputs only: 3-day rain (5 bins), 30-day antecedent rain (3 bins),
    7-day temperature (<0, 0-10, >10 C) and season (4) -> 180 regimes. thr from the training pool."""
    P = D.dyn[:, :, cols.index("total_precipitation_sum")]
    Tm = D.dyn[:, :, cols.index("temperature_2m_mean")]
    u, t = items[:, 0], items[:, 1]
    p3 = P[u, t] + P[u, t - 1] + P[u, t - 2]
    a30 = np.zeros(len(t), np.float32)
    for k in range(3, 33):
        a30 += P[u, t - k]
    t7 = np.mean(np.stack([Tm[u, t - k] for k in range(7)]), 0)
    if thr is None:
        thr = dict(p3=np.quantile(p3, [0.5, 0.8, 0.95, 0.99]).tolist(), a30=np.quantile(a30, [1 / 3, 2 / 3]).tolist())
    b_p3 = np.digitize(p3, thr["p3"])
    b_a30 = np.digitize(a30, thr["a30"])
    b_t = np.digitize(t7, [0.0, 10.0])
    month = D.times[t, 1]
    season = ((month % 12) // 3).astype(np.int64)
    regime = ((b_p3 * 3 + b_a30) * 3 + b_t) * 4 + season
    doy = (month - 1) * 30.4 + D.times[t, 2]
    ctrl = np.stack([np.log1p(p3), np.log1p(a30), t7, np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)], 1)
    return regime.astype(np.int64), 180, thr, ctrl


def air_regime(D, items, cols, thr):
    """Wind sector (4), wind speed (3), dew-point depression (3), current PM2.5 (4), season (4) -> 576 regimes."""
    X = D.dyn
    u, t = items[:, 0], items[:, 1]
    j = {c: i for i, c in enumerate(cols)}
    ang = np.arctan2(X[u, t, j["wd_sin"]], X[u, t, j["wd_cos"]])
    sector = (((ang + np.pi / 4) % (2 * np.pi)) // (np.pi / 2)).astype(np.int64)
    ws = np.digitize(X[u, t, j["WSPM"]], [1.5, 3.0])
    dd = np.digitize(X[u, t, j["TEMP"]] - X[u, t, j["DEWP"]], [3.0, 10.0])
    pm = np.digitize(X[u, t, j["PM2.5"]], [35.0, 75.0, 150.0])
    season = ((D.times[t, 1] % 12) // 3).astype(np.int64)
    regime = (((sector * 3 + ws) * 3 + dd) * 4 + pm) * 4 + season
    hr = D.times[t, 3]
    ctrl = np.stack([np.log1p(np.clip(X[u, t, j["PM2.5"]], 0, None)), X[u, t, j["WSPM"]],
                     X[u, t, j["TEMP"]] - X[u, t, j["DEWP"]], X[u, t, j["TEMP"]],
                     np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)], 1)
    return regime.astype(np.int64), 576, thr, ctrl


def ts_patterns(items, regime, R, cluster_of_unit):
    u = items[:, 0].astype(np.int64)
    g3 = regime
    g2 = 10_000_000 + cluster_of_unit[u].astype(np.int64) * R + regime
    g1 = 1_000_000_000 + u * R + regime
    return np.stack([g1, g2, g3], 1)


# ======================================================================================================
# DOMAIN 4: CHEMISTRY. USPTO-MIT (479k real, atom-mapped patent reactions; Jin et al. 2017).
# Item = one reaction: reactants+reagents (input) -> major product (outcome). Block = one reaction.
# Patterns = the reaction-centre environment at radius 2 (G1), 1 (G2) and 0 (G3), from the atom maps.
# ======================================================================================================
USPTO_MIT_URL = "https://raw.githubusercontent.com/wengong-jin/nips17-rexgen/master/USPTO/data.zip"
SMI_REGEX = r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"


def _rd():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem


def _env_sig(Chem, mol, centers_map, r):
    idx_of = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum()}
    seeds = [idx_of[m] for m in centers_map if m in idx_of]
    if not seeds:
        return ""
    keep, frontier = set(seeds), set(seeds)
    for _ in range(r):
        nxt = set()
        for i in frontier:
            for nb in mol.GetAtomWithIdx(i).GetNeighbors():
                if nb.GetIdx() not in keep:
                    nxt.add(nb.GetIdx())
        keep |= nxt
        frontier = nxt
    m = Chem.RWMol(mol)
    for a in m.GetAtoms():
        a.SetIsotope(1 if a.GetIdx() in seeds else 0)
        a.SetAtomMapNum(0)
    return Chem.MolFragmentToSmiles(m, atomsToUse=sorted(keep), canonical=True, isomericSmiles=True, allHsExplicit=True)


def _clean_smiles(Chem, mol):
    m = Chem.Mol(mol)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)


def parse_reactions(lines):
    """Worker: USPTO-MIT lines 'mapped_rxn edits' -> list of (src, tgt, g1, g2, g3, ctrl) or None."""
    Chem = _rd()
    out = []
    for line in lines:
        try:
            rxn, edits = line.split()
            rs, ps = rxn.split(">>")
            centers = set()
            n_edit = 0
            for e in edits.split(";"):
                a, b = e.split("-")[:2]
                centers.add(int(a))
                centers.add(int(float(b)))
                n_edit += 1
            rm, pm = Chem.MolFromSmiles(rs), Chem.MolFromSmiles(ps)
            if rm is None or pm is None:
                out.append(None)
                continue
            sig = [_env_sig(Chem, rm, centers, r) + ">>" + _env_sig(Chem, pm, centers, r) for r in (2, 1, 0)]
            src, tgt = _clean_smiles(Chem, rm), _clean_smiles(Chem, pm)
            ctrl = (pm.GetNumHeavyAtoms(), n_edit, len(rs.split(".")), len(smiles_tokens(src)), pm.GetRingInfo().NumRings())
            out.append((src, tgt, sig[0], sig[1], sig[2], ctrl))
        except Exception:  # noqa: BLE001
            out.append(None)
    return out


def build_uspto(ctx, workers):
    """data/chem/{pool,test,sel}.npz with src/tgt strings, pattern hashes, controls, strata (G3 class)."""
    import multiprocessing as mp
    root = os.path.join(ctx.work, "data", "chem")
    if all(os.path.exists(os.path.join(root, f"{s}.npz")) for s in ("pool", "test", "sel")):
        return dict(cached=True)
    t0 = time.time()
    z = download(USPTO_MIT_URL, os.path.join(ctx.work, "downloads", "uspto_mit.zip"), expect_min_bytes=1 << 20)
    with zipfile.ZipFile(z) as zf:
        raw = {s: zf.read(f"data/{s}.txt").decode().splitlines() for s in ("train", "valid", "test")}
    summary = {}
    g3_counts = None
    for split, name in (("train", "pool"), ("test", "test"), ("valid", "sel")):
        lines = raw[split]
        cap = ctx.cfg["chem"].get("max_reactions", {}).get(name)
        if cap:
            lines = lines[:cap]
        chunks = [lines[i:i + 2000] for i in range(0, len(lines), 2000)]
        res = []
        if workers > 1:
            with mp.get_context("fork").Pool(workers) as pool:
                for r in pool.imap(parse_reactions, chunks):
                    res.extend(r)
        else:
            for c in chunks:
                res.extend(parse_reactions(c))
        okm = [r is not None for r in res]
        res = [r for r in res if r is not None]
        src = np.array([r[0] for r in res])
        tgt = np.array([r[1] for r in res])
        pat = np.stack([h64_array([r[2] for r in res]), h64_array([r[3] for r in res]), h64_array([r[4] for r in res])], 1)
        ctrl = np.array([r[5] for r in res], np.float32)
        if g3_counts is None:  # strata = the 20 most common radius-0 reaction centres in the pool, else 'other'
            u, c = np.unique(pat[:, 2], return_counts=True)
            g3_counts = u[np.argsort(-c)[:20]]
        strata = np.where(np.isin(pat[:, 2], g3_counts), np.searchsorted(np.sort(g3_counts), pat[:, 2]), 20)
        os.makedirs(root, exist_ok=True)
        np.savez(os.path.join(root, f"{name}.npz"), src=src, tgt=tgt, pat=pat, ctrl=ctrl, strata=strata.astype(np.int16),
                 block=np.arange(len(src), dtype=np.int64))
        summary[name] = dict(n=int(len(src)), failed=int(len(okm) - sum(okm)),
                             distinct=[int(len(np.unique(pat[:, k]))) for k in range(3)])
    summary["seconds"] = time.time() - t0
    return summary


def load_chem(ctx, name):
    z = np.load(os.path.join(ctx.work, "data", "chem", f"{name}.npz"), allow_pickle=False)
    return {k: z[k] for k in z.files}


def smiles_tokens(s):
    return re.findall(SMI_REGEX, s)


def canon(smi):
    Chem = _rd()
    try:
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(m) if m is not None else None
    except Exception:  # noqa: BLE001
        return None


# ======================================================================================================
# MODELS AND THE TRAINER (torch). Chess transition transformer, environmental LSTM, reaction seq2seq.
# One resumable trainer for all: AdamW, warm-up + cosine, bf16 autocast on GPU, gradient clipping,
# atomic checkpoints every few minutes (mirrored to the bucket), resume from the last checkpoint.
# ======================================================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(s):
    random.seed(s)
    np.random.seed(s % (2 ** 32))
    torch.manual_seed(s)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


class ChessWM(nn.Module):
    """Input: 82 state tokens + 3 action tokens (from|drop, to, promotion|drop piece). Output: the 82 tokens of
    the next state. Exact law (python-chess) gives the target; the model sees only logged transitions."""

    def __init__(self, d=256, L=6, heads=8, ff=4):
        super().__init__()
        self.tok = nn.Embedding(N_STATE * STATE_VOCAB, d)
        self.a_from = nn.Embedding(65, d)
        self.a_to = nn.Embedding(64, d)
        self.a_pt = nn.Embedding(7, d)
        self.pos = nn.Parameter(torch.zeros(1, N_STATE + 3, d))
        layer = nn.TransformerEncoderLayer(d, heads, ff * d, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, STATE_VOCAB)
        self.register_buffer("offs", torch.arange(N_STATE).view(1, -1) * STATE_VOCAB, persistent=False)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, S, A):
        x = self.tok(S.long() + self.offs)
        a = torch.stack([self.a_from(A[:, 0].long()), self.a_to(A[:, 1].long()), self.a_pt(A[:, 2].long())], 1)
        h = self.enc(torch.cat([x, a], 1) + self.pos)
        return self.head(self.norm(h[:, :N_STATE]))


class TSModel(nn.Module):
    """Entity-aware LSTM in the style of rainfall-runoff benchmarks: dynamic inputs + static attributes."""

    def __init__(self, n_in, hidden, n_out, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(self.drop(h[:, -1]))


class Seq2Seq(nn.Module):
    def __init__(self, vocab, d=256, L=4, heads=8, ff=4, max_len=320):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.tf = nn.Transformer(d, heads, L, L, ff * d, dropout=0.1, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, vocab)
        self.d = d

    def _e(self, x):
        p = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        return self.emb(x) * math.sqrt(self.d) + self.pos(p)

    def encode(self, src):
        return self.tf.encoder(self._e(src), src_key_padding_mask=src.eq(0))

    def decode(self, mem, src, tgt_in):
        T = tgt_in.shape[1]
        causal = torch.triu(torch.full((T, T), float("-inf"), device=src.device), 1)
        h = self.tf.decoder(self._e(tgt_in), mem, tgt_mask=causal, tgt_key_padding_mask=tgt_in.eq(0),
                            memory_key_padding_mask=src.eq(0))
        return self.out(h)

    def forward(self, src, tgt_in):
        return self.decode(self.encode(src), src, tgt_in)


def train_loop(model, batch_fn, loss_fn, steps, lr, ckpt_path, store=None, ckpt_rel=None, ckpt_every_min=10,
               warmup_frac=0.05, wd=0.01, log_every=500, deadline=None, tag="", gen=None):
    """Resumable training. batch_fn(step) -> batch; loss_fn(model, batch) -> scalar loss.
    Returns dict(loss_curve, steps_done, steps_per_s, finished)."""
    d = dev()
    model.to(d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warm = max(1, int(warmup_frac * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(steps, 1)))))
    start, curve = 0, []
    if ckpt_path and store is not None and ckpt_rel:
        store.get(ckpt_rel)
    if ckpt_path and os.path.exists(ckpt_path):
        st = torch.load(ckpt_path, map_location=d, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start, curve = st["step"], st["curve"]
        torch.set_rng_state(st["rng_cpu"])
        # exact resume: the batch sampler and the GPU random state continue where they stopped
        if st.get("rng_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["rng_cuda"])
        if gen is not None:
            if st.get("gen") is not None:
                gen.set_state(st["gen"])
            else:  # checkpoint from an older notebook version: move to a fresh, step-specific stream
                gen.manual_seed(gen.initial_seed() + start)
        log(f"  {tag}: resumed at step {start:,}/{steps:,}")
    use_amp = d.type == "cuda"
    model.train()
    t0, t_ck, s0 = time.time(), time.time(), start
    acc, nacc = 0.0, 0
    finished = True
    t_w, s_w = None, None  # time after 10 warm-up steps (kernel selection, allocator growth)
    step = start

    def _save(step):
        if not ckpt_path:
            return
        st = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, curve=curve,
                  rng_cpu=torch.get_rng_state(),
                  rng_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                  gen=gen.get_state() if gen is not None else None)
        tmp = ckpt_path + ".tmp"
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(st, tmp)
        os.replace(tmp, ckpt_path)
        if store is not None and ckpt_rel:
            store.put(ckpt_rel)

    for step in range(start, steps):
        batch = batch_fn(step)
        with torch.autocast(device_type=d.type, dtype=torch.bfloat16, enabled=use_amp):
            loss = loss_fn(model, batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{tag}: loss became {loss.item()} at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        acc += float(loss.detach())
        nacc += 1
        if step == s0 + 10:
            t_w, s_w = time.time(), step + 1
        if (step + 1) % log_every == 0 or step + 1 == steps:
            curve.append((step + 1, acc / nacc))
            log(f"  {tag}: step {step + 1:,}/{steps:,} loss {acc / nacc:.4f} "
                f"({(step + 1 - s0) / max(time.time() - t0, 1e-9):.1f} steps/s)")
            acc, nacc = 0.0, 0
        if time.time() - t_ck > ckpt_every_min * 60:
            _save(step + 1)
            t_ck = time.time()
        if deadline is not None and time.time() > deadline:
            _save(step + 1)
            finished = False
            log(f"  {tag}: session deadline reached at step {step + 1:,}; checkpoint saved, the next session resumes")
            break
    t_end = time.time()
    sps = (max(step + 1 - s0, 1)) / max(t_end - t0, 1e-9) if steps > start else float("nan")
    sps_w = (step + 1 - s_w) / max(t_end - t_w, 1e-9) if (t_w is not None and step + 1 > s_w) else sps
    if finished and ckpt_path:
        _save(steps)
    return dict(loss_curve=curve, steps_done=steps if finished else step + 1, steps_per_s=sps, steps_per_s_warm=sps_w,
                finished=finished, n_params=n_params(model), seconds=t_end - t0, steps=steps)


def gpu_free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def vram_gb():
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1e9


# ======================================================================================================
# DOMAIN ADAPTERS: one interface for the four domains, so every hypothesis test is the same code.
#   load(ctx, system)              -> DS with pool / tests / sel (patterns, blocks, controls, strata, inputs)
#   train(ctx, DS, idx, mk, seed, steps, tag, ck) -> model, info
#   evaluate(ctx, DS, model, test) -> dict(err (primary), bin (0/1 error), conf (higher = surer), pid)
# ======================================================================================================
def _take(d, idx):
    return {k: (v[idx] if hasattr(v, "__len__") and len(v) == len(d["block"]) else v) for k, v in d.items()}


def _onehot(x, n):
    o = np.zeros((len(x), n), np.float32)
    o[np.arange(len(x)), np.clip(np.asarray(x, int), 0, n - 1)] = 1
    return o


def block_ranks(block):
    """Rank of each item's block in order of first appearance (data-size subsets keep the first n blocks)."""
    u, first = np.unique(block, return_index=True)
    order = u[np.argsort(first)]
    rank = np.empty(len(u), np.int64)
    rank[np.searchsorted(u, order)] = np.arange(len(u))
    return rank[np.searchsorted(u, block)]


# ------------------------------------------------------------------------------------------------ chess
class ChessDomain:
    name = "chess"
    binary = True

    def systems(self, cfg):
        return list(cfg["chess"]["systems"])

    def prepare(self, ctx, system):
        c = ctx.cfg["chess"]
        root = os.path.join(ctx.work, "data", "chess", system)
        if all(os.path.exists(os.path.join(root, s, "S.npy")) for s in ("pool", "test_human", "test_rand", "sel")):
            return dict(cached=True)
        n = c["n_games"].get(system, c["n_games"]["default"])
        return build_chess_system(ctx, system, n, c["n_rand_positions"], c["n_sel_positions"], c["holdout_frac"],
                                  ctx.workers)

    def data_rel(self, system):
        return f"data/chess/{system}"

    def _ctrl(self, d):
        c = np.asarray(d["ctrl"], np.float32)
        piece = _onehot(c[:, 0], PIECE_CTRL)
        flags = np.stack([(c[:, 4].astype(int) >> k) & 1 for k in range(3)], 1).astype(np.float32)
        return np.hstack([piece, c[:, 1:3], c[:, 3:4], flags, c[:, 5:6]]), c[:, 0].astype(np.int16)

    def load(self, ctx, system):
        root = os.path.join(ctx.work, "data", "chess", system)
        DS = SimpleNamespace(domain="chess", system=system, binary=True)
        DS.pool = load_arrays(os.path.join(root, "pool"))
        DS.pool["rank"] = block_ranks(np.asarray(DS.pool["block"]))
        DS.tests = {}
        cap = ctx.cfg["chess"]["max_test_items"]
        for t in ("test_human", "test_rand"):
            d = load_arrays(os.path.join(root, t))
            n = len(d["block"])
            if n > cap:
                keep = np.sort(np.random.default_rng(7).choice(n, cap, replace=False))
                d = {k: np.asarray(v[keep]) for k, v in d.items()}
            else:
                d = {k: np.asarray(v) for k, v in d.items()}
            DS.tests[t] = d
        DS.sel = {k: np.asarray(v) for k, v in load_arrays(os.path.join(root, "sel")).items()}
        for d in [DS.pool] + list(DS.tests.values()):
            if "ctrlm" not in d:
                d["ctrlm"], d["strata"] = self._ctrl(d)
        DS.primary_ood, DS.id_test, DS.ood_tests = "test_rand", "test_human", ["test_rand"]
        DS.n_blocks = int(DS.pool["rank"].max()) + 1
        DS.size_grid = [s for s in ctx.cfg["chess"]["sizes"] if s <= DS.n_blocks] or [DS.n_blocks]
        if ctx.cfg["chess"]["sizes"][-1] > DS.n_blocks and DS.n_blocks not in DS.size_grid:
            DS.size_grid.append(DS.n_blocks)
        return DS

    def steps_for(self, ctx, n_items, mk):
        c = ctx.cfg["chess"]["train"]
        return int(np.clip(c["epochs"] * n_items / c["batch"], c["min_steps"], c["max_steps"][mk]))

    def train(self, ctx, DS, idx, mk, seed, steps, tag, ck):
        c = ctx.cfg["chess"]
        seed_all(seed)
        d = dev()
        idx = np.sort(np.asarray(idx))
        ram_guard(len(idx) * 170 / 1e9, f"{tag}: training arrays")
        S = torch.empty((len(idx), N_STATE), dtype=torch.uint8, device=d)
        A = torch.empty((len(idx), 3), dtype=torch.uint8, device=d)
        S2 = torch.empty((len(idx), N_STATE), dtype=torch.uint8, device=d)
        for i in range(0, len(idx), 1_000_000):  # chunked copy: never a second full copy in RAM
            j = idx[i:i + 1_000_000]
            S[i:i + len(j)] = torch.from_numpy(np.asarray(DS.pool["S"][j]))
            A[i:i + len(j)] = torch.from_numpy(np.asarray(DS.pool["A"][j]))
            S2[i:i + len(j)] = torch.from_numpy(np.asarray(DS.pool["S2"][j]))
        model = ChessWM(**c["models"][mk])
        g = torch.Generator(device=d)
        g.manual_seed(seed)
        B = c["train"]["batch"]

        def batch_fn(step):
            k = torch.randint(0, len(idx), (B,), device=d, generator=g)
            return S[k], A[k], S2[k]

        def loss_fn(m, b):
            logits = m(b[0], b[1])
            return F.cross_entropy(logits.reshape(-1, STATE_VOCAB).float(), b[2].reshape(-1).long())

        info = train_loop(model, batch_fn, loss_fn, steps, c["train"]["lr"][mk], ck[0], ctx.store, ck[1],
                          deadline=ctx.deadline, tag=tag, log_every=getattr(ctx, "log_every", 500), gen=g)
        del S, A, S2
        gpu_free()
        return model, info

    @torch.inference_mode()
    def evaluate(self, ctx, DS, model, test):
        d = dev()
        T = DS.tests[test]
        model.eval().to(d)
        err, conf, pid = [], [], []
        for i in range(0, len(T["block"]), 4096):
            S = torch.from_numpy(np.asarray(T["S"][i:i + 4096])).to(d)
            A = torch.from_numpy(np.asarray(T["A"][i:i + 4096])).to(d)
            S2 = torch.from_numpy(np.asarray(T["S2"][i:i + 4096])).to(d)
            with torch.autocast(device_type=d.type, dtype=torch.bfloat16, enabled=d.type == "cuda"):
                lg = model(S, A).float()
            lp = F.log_softmax(lg, -1)
            pr = lg.argmax(-1)
            ok = (pr == S2.long()).all(1)
            err.append((~ok).cpu().numpy())
            conf.append(lp.max(-1).values.sum(1).cpu().numpy())
            pid.append((pr.cpu().numpy().astype(np.int64) * (np.arange(N_STATE) % 7 + 1)).sum(1))
        e = np.concatenate(err).astype(np.float32)
        model.train()
        return dict(err=e, bin=e.astype(np.uint8), conf=np.concatenate(conf).astype(np.float32), pid=np.concatenate(pid))


# ------------------------------------------------------------------------------------------------ environment
class EnvDomain:
    """Rivers (system 'rivers') and air (system 'beijing')."""
    binary = False

    def __init__(self, name):
        self.name = name

    def systems(self, cfg):
        return ["rivers"] if self.name == "hydro" else ["beijing"]

    def prepare(self, ctx, system):
        if self.name == "hydro":
            return build_caravan(ctx, tuple(ctx.cfg["hydro"]["subsets"]))
        return build_beijing(ctx)

    def data_rel(self, system):
        return "data/hydro" if self.name == "hydro" else "data/air"

    # ---- loading: builds item sets, regimes, clusters, controls
    def load(self, ctx, system):
        c = ctx.cfg[self.name]
        DS = SimpleNamespace(domain=self.name, system=system, binary=False)
        rng = np.random.default_rng(c["split_seed"])
        if self.name == "hydro":
            Dm, cols, scols = load_hydro(ctx, c["subsets"][0])
            U = Dm.dyn.shape[0]
            perm = rng.permutation(U)
            n_pub = int(round(c["pub_frac"] * U))
            pub, tr = np.sort(perm[:n_pub]), np.sort(perm[n_pub:])
            ti = lambda ymd: time_index(Dm, *ymd)
            pool = valid_items(Dm, tr, ti(c["train_period"][0]), ti(c["train_period"][1]))
            test_id = valid_items(Dm, tr, ti(c["test_period"][0]), ti(c["test_period"][1]))
            test_pub = valid_items(Dm, pub, ti(c["test_period"][0]), ti(c["test_period"][1]))
            sel = valid_items(Dm, pub, ti(c["sel_period"][0]), ti(c["sel_period"][1]), need_target=False)
            regime_fn = hydro_regime
            DS.data = {"main": Dm}
            tests = {"test_id": ("main", test_id), "test_pub": ("main", test_pub)}
            if len(c["subsets"]) > 1:
                Dg, colsg, scolsg = load_hydro(ctx, c["subsets"][1])
                if colsg == cols and scolsg == scols:
                    gb = valid_items(Dg, np.arange(Dg.dyn.shape[0]), time_index(Dg, *c["test_period"][0]),
                                     time_index(Dg, *c["test_period"][1]))
                    DS.data["gb"] = Dg
                    tests["test_gb"] = ("gb", gb)
                else:
                    log(f"  hydro: {c['subsets'][1]} columns differ from {c['subsets'][0]}; cross-continent test skipped")
            DS.primary_ood, DS.id_test = "test_id", "test_id"
            DS.ood_tests = [t for t in ("test_pub", "test_gb") if t in tests]
            static_all = {k: D.static for k, D in DS.data.items()}
        else:
            Dm, cols = load_air(ctx)
            U = Dm.dyn.shape[0]
            perm = rng.permutation(U)
            held, tr = np.sort(perm[:c["n_heldout_stations"]]), np.sort(perm[c["n_heldout_stations"]:])
            def ti(ymd):
                k = Dm.times[:, 0] * 10000 + Dm.times[:, 1] * 100 + Dm.times[:, 2]
                return int(np.searchsorted(k, ymd[0] * 10000 + ymd[1] * 100 + ymd[2]))
            pool = valid_items(Dm, tr, ti(c["train_period"][0]), ti(c["train_period"][1]))
            test_id = valid_items(Dm, tr, ti(c["test_period"][0]), ti(c["test_period"][1]))
            test_st = valid_items(Dm, held, ti(c["test_period"][0]), ti(c["test_period"][1]))
            sel = valid_items(Dm, held, ti(c["train_period"][0]), ti(c["train_period"][1]), need_target=False)
            regime_fn = air_regime
            DS.data = {"main": Dm}
            tests = {"test_id": ("main", test_id), "test_station": ("main", test_st)}
            DS.primary_ood, DS.id_test, DS.ood_tests = "test_id", "test_id", ["test_station"]
            static_all = None
        DS.cols, DS.regime_fn = cols, regime_fn
        # clusters of units (G2): k-means on static attributes (rivers) or on mean training inputs (air)
        Dm = DS.data["main"]
        if self.name == "hydro":
            feats = np.nan_to_num(Dm.static)
            mu, sd = feats[tr].mean(0), feats[tr].std(0) + 1e-6
            C = _kmeans((feats[tr] - mu) / sd, c["n_clusters"], seed=c["split_seed"])
            DS.cluster = {"main": _assign((feats - mu) / sd, C)}
            if "gb" in DS.data:
                fg = np.nan_to_num(DS.data["gb"].static)
                DS.cluster["gb"] = _assign((fg - mu) / sd, C)
        else:
            t_hi = ti(c["train_period"][1])
            feats = np.nanmean(Dm.dyn[:, :t_hi, :], 1)
            mu, sd = feats[tr].mean(0), feats[tr].std(0) + 1e-6
            C = _kmeans((feats[tr] - mu) / sd, c["n_clusters"], seed=c["split_seed"])
            DS.cluster = {"main": _assign((feats - mu) / sd, C)}
        # regimes and patterns
        reg, R, thr, ctrl = regime_fn(Dm, pool, cols, None)
        DS.thr, DS.R = thr, R

        def pack(key, items):
            D = DS.data[key]
            r, _, _, ct = regime_fn(D, items, cols, thr)
            pat = ts_patterns(items, r, R, DS.cluster[key])
            if key != "main":   # other continent: unit ids must not collide with the main set
                pat[:, 0] += 500_000_000_000
            if self.name == "hydro":
                wy = D.times[items[:, 1], 0] + (D.times[items[:, 1], 1] >= 10)
                block = items[:, 0].astype(np.int64) * 10000 + wy
            else:
                week = items[:, 1] // (24 * 7)
                block = items[:, 0].astype(np.int64) * 100000 + week
            if key != "main":
                block += 10 ** 12
            st = D.static[items[:, 0]] if D.static.shape[1] else np.zeros((len(items), 0), np.float32)
            cm = np.hstack([ct, np.nan_to_num(st)]).astype(np.float32)
            return dict(items=items, key=key, pat=pat, block=block, ctrlm=cm,
                        strata=DS.cluster[key][items[:, 0]].astype(np.int16))

        DS.pool = pack("main", pool)
        DS.pool["rank"] = block_ranks(DS.pool["block"])
        DS.tests = {t: pack(k, it) for t, (k, it) in tests.items()}
        DS.sel = pack("main", sel)
        DS.n_blocks = int(DS.pool["rank"].max()) + 1
        # data-size grid = number of training UNITS (basins / stations-weeks) - see subset()
        DS.size_grid = list(c["sizes"])
        # normalisation (training pool only)
        x = Dm.dyn[pool[:, 0], pool[:, 1]]
        DS.mu, DS.sd = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6
        if self.name == "hydro":
            s = np.nan_to_num(Dm.static[tr])
            DS.smu, DS.ssd = s.mean(0), s.std(0) + 1e-6
            q = Dm.tgt[pool[:, 0], pool[:, 1]]
            DS.qmu, DS.qsd = float(np.nanmean(q)), float(np.nanstd(q) + 1e-6)
            DS.qstd_unit = {k: np.nanstd(D.tgt, 1) + 1e-3 for k, D in DS.data.items()}
        else:
            y = Dm.tgt[pool[:, 0], pool[:, 1]]
            DS.ymu, DS.ysd = float(np.nanmean(y)), float(np.nanstd(y) + 1e-6)
        DS.train_units = tr
        return DS

    def subset(self, DS, size):
        """hydro: first `size` training basins (seeded order); air: first `size` fraction of weeks per station."""
        if self.name == "hydro":
            order = np.random.default_rng(11).permutation(DS.train_units)[:int(size)]
            return np.where(np.isin(DS.pool["items"][:, 0], order))[0]
        r = DS.pool["rank"]
        return np.where(r < max(1, int(round(size * DS.n_blocks))))[0]

    def steps_for(self, ctx, n_items, mk):
        c = ctx.cfg[self.name]["train"]
        return int(np.clip(c["epochs"] * n_items / c["batch"], c["min_steps"], c["max_steps"][mk]))

    def _gpu_data(self, DS):
        d = dev()
        if getattr(DS, "_gpu", None) is None:
            DS._gpu = {}
            for k, D in DS.data.items():
                x = (np.nan_to_num(D.dyn) - DS.mu) / DS.sd
                x = np.nan_to_num(x).astype(np.float32)
                st = ((np.nan_to_num(D.static) - DS.smu) / DS.ssd).astype(np.float32) if self.name == "hydro" else None
                DS._gpu[k] = dict(x=torch.from_numpy(x).to(d), st=None if st is None else torch.from_numpy(st).to(d),
                                  y=torch.from_numpy(np.nan_to_num(D.tgt).astype(np.float32)).to(d), L=D.L, H=D.H)
        return DS._gpu

    def _windows(self, G, items_t):
        u, t = items_t[:, 0].long(), items_t[:, 1].long()
        L = G["L"]
        tt = t.view(-1, 1) + torch.arange(-L + 1, 1, device=t.device).view(1, -1)
        x = G["x"][u.view(-1, 1), tt]
        if G["st"] is not None:
            x = torch.cat([x, G["st"][u].unsqueeze(1).expand(-1, L, -1)], -1)
        return x

    def _target(self, G, items_t, DS):
        u, t = items_t[:, 0].long(), items_t[:, 1].long()
        if G["H"] == 1:
            return ((G["y"][u, t] - DS.qmu) / DS.qsd).unsqueeze(1)
        tt = t.view(-1, 1) + torch.arange(1, G["H"] + 1, device=t.device).view(1, -1)
        return (G["y"][u.view(-1, 1), tt] - DS.ymu) / DS.ysd

    def train(self, ctx, DS, idx, mk, seed, steps, tag, ck):
        c = ctx.cfg[self.name]
        seed_all(seed)
        d = dev()
        G = self._gpu_data(DS)["main"]
        it = torch.from_numpy(DS.pool["items"][np.sort(idx)]).to(d)
        n_in = G["x"].shape[2] + (G["st"].shape[1] if G["st"] is not None else 0)
        model = TSModel(n_in, c["models"][mk]["hidden"], G["H"], c["models"][mk].get("dropout", 0.3))
        g = torch.Generator(device=d)
        g.manual_seed(seed)
        B = c["train"]["batch"]
        if self.name == "hydro":
            w = torch.from_numpy((1.0 / (DS.qstd_unit["main"] / DS.qsd + 0.1) ** 2).astype(np.float32)).to(d)

        def batch_fn(step):
            k = torch.randint(0, len(it), (B,), device=d, generator=g)
            b = it[k]
            return self._windows(G, b), self._target(G, b, DS), b

        def loss_fn(m, b):
            p = m(b[0]).float()
            if self.name == "hydro":
                return ((p - b[1]) ** 2 * w[b[2][:, 0].long()].unsqueeze(1)).mean()
            return F.mse_loss(p, b[1])

        info = train_loop(model, batch_fn, loss_fn, steps, c["train"]["lr"], ck[0], ctx.store, ck[1],
                          deadline=ctx.deadline, tag=tag, log_every=getattr(ctx, "log_every", 500), gen=g)
        return model, info

    @torch.inference_mode()
    def evaluate(self, ctx, DS, model, test):
        d = dev()
        T = DS.tests[test]
        G = self._gpu_data(DS)[T["key"]]
        model.eval().to(d)
        preds = []
        it = torch.from_numpy(T["items"]).to(d)
        for i in range(0, len(it), 4096):
            preds.append(model(self._windows(G, it[i:i + 4096])).float().cpu().numpy())
        P = np.concatenate(preds)
        D = DS.data[T["key"]]
        u, t = T["items"][:, 0], T["items"][:, 1]
        if self.name == "hydro":
            qhat = P[:, 0] * DS.qsd + DS.qmu
            e = np.abs(qhat - D.tgt[u, t]) / DS.qstd_unit[T["key"]][u]
            point = qhat
        else:
            tt = t[:, None] + np.arange(1, D.H + 1)[None]
            yhat = P * DS.ysd + DS.ymu
            e = np.abs(yhat - D.tgt[u[:, None], tt]).mean(1)
            point = yhat.mean(1)
        model.train()
        e = e.astype(np.float32)
        thr = np.quantile(e, 0.9)
        return dict(err=e, bin=(e >= thr).astype(np.uint8), conf=np.zeros(len(e), np.float32), pid=point.astype(np.float32))


# ------------------------------------------------------------------------------------------------ chemistry
class ChemDomain:
    name = "chem"
    binary = True
    PAD, BOS, EOS, UNK = 0, 1, 2, 3

    def systems(self, cfg):
        return ["uspto"]

    def prepare(self, ctx, system):
        return build_uspto(ctx, ctx.workers)

    def data_rel(self, system):
        return "data/chem"

    def _vocab(self, ctx, DS):
        path = os.path.join(ctx.work, "data", "chem", "vocab.json")
        v = jload(path)
        if v is None:
            from collections import Counter
            cnt = Counter()
            for s in list(DS.pool["src"]) + list(DS.pool["tgt"]):
                cnt.update(smiles_tokens(str(s)))
            v = ["<pad>", "<bos>", "<eos>", "<unk>"] + [t for t, _ in cnt.most_common()]
            jdump(v, path)
        return v

    def _encode(self, strings, L, bos=False):
        out = np.zeros((len(strings), L), np.int16)
        too_long = np.zeros(len(strings), bool)
        for i, s in enumerate(strings):
            ids = [self.stoi.get(t, self.UNK) for t in smiles_tokens(str(s))]
            if bos:
                ids = [self.BOS] + ids + [self.EOS]
            if len(ids) > L:
                too_long[i] = True
                ids = ids[:L]
            out[i, :len(ids)] = ids
        return out, too_long

    def load(self, ctx, system):
        c = ctx.cfg["chem"]
        DS = SimpleNamespace(domain="chem", system=system, binary=True)
        DS.pool = load_chem(ctx, "pool")
        T = load_chem(ctx, "test")
        if len(T["block"]) > c["max_test_items"]:  # greedy decoding is the slow part; a fixed random subset
            T = _take(T, np.sort(np.random.default_rng(7).choice(len(T["block"]), c["max_test_items"], replace=False)))
        DS.tests = {"test": T}
        DS.sel = load_chem(ctx, "sel")
        self.vocab = self._vocab(ctx, DS)
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        for d in [DS.pool, DS.sel] + list(DS.tests.values()):
            d["X"], lx = self._encode(d["src"], c["max_src"])
            d["Y"], ly = self._encode(d["tgt"], c["max_tgt"], bos=True)
            d["too_long"] = lx | ly
            cm = np.asarray(d["ctrl"], np.float32)
            d["ctrlm"] = np.hstack([np.log1p(cm), _onehot(np.minimum(cm[:, 2], 5), 6)]).astype(np.float32)
        DS.pool["rank"] = np.arange(len(DS.pool["block"]))
        DS.primary_ood, DS.id_test, DS.ood_tests = "test", "test", ["test"]
        DS.n_blocks = len(DS.pool["block"])
        DS.size_grid = [s for s in c["sizes"] if s <= DS.n_blocks] or [DS.n_blocks]
        return DS

    def steps_for(self, ctx, n_items, mk):
        c = ctx.cfg["chem"]["train"]
        return int(np.clip(c["epochs"] * n_items / c["batch"], c["min_steps"], c["max_steps"][mk]))

    def train(self, ctx, DS, idx, mk, seed, steps, tag, ck):
        c = ctx.cfg["chem"]
        seed_all(seed)
        d = dev()
        idx = np.sort(idx)
        idx = idx[~DS.pool["too_long"][idx]]
        X = torch.from_numpy(DS.pool["X"][idx].astype(np.int64)).to(d)
        Y = torch.from_numpy(DS.pool["Y"][idx].astype(np.int64)).to(d)
        model = Seq2Seq(len(self.vocab), **c["models"][mk], max_len=max(c["max_src"], c["max_tgt"]) + 2)
        g = torch.Generator(device=d)
        g.manual_seed(seed)
        B = c["train"]["batch"]

        def batch_fn(step):
            k = torch.randint(0, len(X), (B,), device=d, generator=g)
            x, y = X[k], Y[k]
            lx = int(x.ne(0).sum(1).max())
            ly = int(y.ne(0).sum(1).max())
            return x[:, :lx], y[:, :ly]

        def loss_fn(m, b):
            x, y = b
            lg = m(x, y[:, :-1])
            return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), y[:, 1:].reshape(-1), ignore_index=0,
                                   label_smoothing=0.0)

        info = train_loop(model, batch_fn, loss_fn, steps, c["train"]["lr"][mk], ck[0], ctx.store, ck[1],
                          deadline=ctx.deadline, tag=tag, log_every=getattr(ctx, "log_every", 500), gen=g)
        del X, Y
        gpu_free()
        return model, info

    @torch.inference_mode()
    def evaluate(self, ctx, DS, model, test):
        c = ctx.cfg["chem"]
        d = dev()
        T = DS.tests[test]
        model.eval().to(d)
        n = len(T["block"])
        err = np.ones(n, np.float32)
        conf = np.full(n, -1e9, np.float32)
        pid = np.zeros(n, np.int64)
        Lmax = c["max_tgt"]
        for i in range(0, n, c["eval_batch"]):
            x = torch.from_numpy(T["X"][i:i + c["eval_batch"]].astype(np.int64)).to(d)
            x = x[:, :max(1, int(x.ne(0).sum(1).max()))]
            with torch.autocast(device_type=d.type, dtype=torch.bfloat16, enabled=d.type == "cuda"):
                mem = model.encode(x)
                ys = torch.full((len(x), 1), self.BOS, dtype=torch.long, device=d)
                lp = torch.zeros(len(x), device=d)
                done = torch.zeros(len(x), dtype=torch.bool, device=d)
                for _ in range(Lmax - 1):
                    lg = model.decode(mem, x, ys)[:, -1].float()
                    logp = F.log_softmax(lg, -1)
                    nxt = logp.argmax(-1)
                    lp += torch.where(done, torch.zeros_like(lp), logp.max(-1).values)
                    nxt = torch.where(done, torch.zeros_like(nxt), nxt)
                    ys = torch.cat([ys, nxt.unsqueeze(1)], 1)
                    done |= nxt.eq(self.EOS)
                    if bool(done.all()):
                        break
            ys = ys.cpu().numpy()
            lens = (ys != 0).sum(1)
            for j in range(len(ys)):
                toks = []
                for t in ys[j, 1:]:
                    if t in (self.EOS, self.PAD):
                        break
                    toks.append(self.vocab[t])
                pred = "".join(toks)
                cp = canon(pred)
                k = i + j
                err[k] = 0.0 if (cp is not None and cp == str(T["tgt"][k])) else 1.0
                conf[k] = float(lp[j]) / max(int(lens[j]), 1)
                pid[k] = h64(cp if cp is not None else "INVALID:" + pred)
        model.train()
        return dict(err=err, bin=err.astype(np.uint8), conf=conf, pid=pid)


DOMAINS = {"chess": ChessDomain(), "hydro": EnvDomain("hydro"), "air": EnvDomain("air"), "chem": ChemDomain()}


def subset_idx(dom, DS, size):
    if hasattr(dom, "subset"):
        return dom.subset(DS, size)
    return np.where(np.asarray(DS.pool["rank"]) < int(size))[0]


def train_counts(DS, idx, test):
    """Witness counts (n_test, 3) of each test item's pattern at G1..G3, in the training subset idx."""
    tp = np.asarray(DS.pool["pat"])[np.sort(idx)]
    q = np.asarray(DS.tests[test]["pat"]) if isinstance(test, str) else np.asarray(test)
    return np.stack([witness_counts(tp[:, k], q[:, k]) for k in range(3)], 1)


# ======================================================================================================
# THE WORK PLAN AND THE RUNNER. Everything the notebook does is a named "unit" with dependencies:
#   data -> smoke -> training grid -> analysis -> deletion -> curation -> larger models.
# A unit is done when results/<unit>.json exists in the bucket. Failed units leave results/<unit>.error.json with
# the traceback and a diagnosis. Several machines can run this same notebook: each claims a unit before running it.
# ======================================================================================================
CUR_TEST = {"chess": "test_rand", "hydro": "test_pub", "air": "test_station", "chem": "test"}
DEL_TEST = {"chess": "test_human", "hydro": "test_id", "air": "test_id", "chem": "test"}


class GateFailed(RuntimeError):
    """A technical check of the smoke stage failed. Not retried: the same data give the same answer."""


def size_tag(size):
    return f"n{size:g}" if isinstance(size, float) else f"n{int(size)}"


def systems_in_order(cfg):
    out = []
    for item in cfg["system_order"]:
        dom, s = item.split("/")
        if dom in cfg["domains"] and (dom != "chess" or s in cfg["chess"]["systems"]):
            out.append((dom, s))
    return out


def planned_sizes(cfg, dom, s):
    c = cfg[dom]
    return list(c.get("sizes_by_system", {}).get(s, c["sizes"]))


def model_keys(cfg, dom, s):
    return ["S"] + (["M"] if s in cfg[dom].get("m_systems", []) else [])


def grid_name(dom, s, mk, size, seed):
    return f"train/{dom}/{s}/{mk}/{size_tag(size)}/s{seed}"


def plan_units(cfg):
    """Every unit of the study, in priority order. A machine always takes the first unit whose
    dependencies are done and that no other machine holds."""
    U = []

    def add(name, kind, dom, s, deps, **args):
        U.append(SimpleNamespace(name=name, kind=kind, dom=dom, sys=s, deps=list(deps), args=args))

    systems = systems_in_order(cfg)
    for dom, s in systems:
        add(f"data/{dom}/{s}", "data", dom, s, [])
    for dom, s in systems:
        add(f"smoke/{dom}/{s}", "smoke", dom, s, [f"data/{dom}/{s}"])
    for dom, s in systems:  # main grid with the small model, then its analysis
        names = []
        for size in planned_sizes(cfg, dom, s):
            for seed in cfg["seeds"]["S"]:
                n = grid_name(dom, s, "S", size, seed)
                add(n, "train", dom, s, [f"smoke/{dom}/{s}"], mode="grid", mk="S", size=size, seed=seed)
                names.append(n)
        add(f"analysis/{dom}/{s}/S", "analysis", dom, s, names, stage="S")
    if cfg.get("candidates", {}).get("enabled"):   # round 2: candidate mechanisms, right after each system's analysis
        for dom, s in systems:
            add(f"cand/{dom}/{s}", "cand", dom, s, [f"analysis/{dom}/{s}/S"])
    if cfg.get("closure", {}).get("enabled"):      # the method: closure learner vs the transformer world model
        for dom, s in systems:
            if dom == "chess":
                add(f"closure/{dom}/{s}", "closure", dom, s, [f"analysis/{dom}/{s}/S"])
    if cfg["deletion"]["enabled"]:
        for dom, s in systems:
            names = []
            vs = cfg[dom]["verdict_size"]
            for level in cfg["deletion"]["levels"]:
                for seed in cfg["deletion"]["seeds"]:
                    n = f"delete/{dom}/{s}/{level}/s{seed}"
                    add(n, "train", dom, s, [f"smoke/{dom}/{s}"], mode="delete", mk="S", size=vs, seed=seed, level=level)
                    names.append(n)
            base = [grid_name(dom, s, "S", vs, seed) for seed in cfg["deletion"]["seeds"]]
            add(f"deletion_analysis/{dom}/{s}", "deletion_analysis", dom, s, names + base)
    if cfg["curation"]["enabled"]:
        for dom, s in systems:
            names = []
            for budget in cfg["curation"]["budgets"][dom]:
                for method in cfg["curation"]["methods"]:
                    for seed in cfg["curation"]["seeds"]:
                        n = f"curate/{dom}/{s}/{method}/b{budget}/s{seed}"
                        add(n, "train", dom, s, [f"smoke/{dom}/{s}"], mode="curate", mk="S", size=None, seed=seed,
                            method=method, budget=budget)
                        names.append(n)
            add(f"curation_analysis/{dom}/{s}", "curation_analysis", dom, s, names)
    for dom, s in systems:  # the larger model, last
        if "M" not in model_keys(cfg, dom, s):
            continue
        names = []
        for size in planned_sizes(cfg, dom, s):
            for seed in cfg["seeds"]["M"]:
                n = grid_name(dom, s, "M", size, seed)
                add(n, "train", dom, s, [f"smoke/{dom}/{s}"], mode="grid", mk="M", size=size, seed=seed)
                names.append(n)
        s_names = [grid_name(dom, s, "S", size, seed) for size in planned_sizes(cfg, dom, s) for seed in cfg["seeds"]["S"]]
        add(f"analysis/{dom}/{s}/SM", "analysis", dom, s, names + s_names, stage="SM")
    return U


# ------------------------------------------------------------------------------------------------- context
def _code_hash():
    try:
        with open(__file__, "rb") as f:
            return hashlib.blake2b(f.read(), digest_size=6).hexdigest()
    except OSError:
        return "unknown"


def make_ctx(work, cfg, store, host, deadline, workers):
    ctx = SimpleNamespace(work=work, cfg=cfg, store=store, host=host, deadline=deadline, workers=workers,
                          log_every=500, _ds=None, _ds_key=None, code=_code_hash(),
                          session=f"{host}-{int(time.time())}")
    ctx.claims = Claims(store, host, stale_min=cfg["claim_stale_min"])
    return ctx


def ensure_data(ctx, dom, s):
    rel = DOMAINS[dom].data_rel(s)
    marker = os.path.join(ctx.work, *rel.split("/"), "_DONE.json")
    if os.path.exists(marker):
        return "local"
    if ctx.store.get(f"{rel}/_DONE.json"):
        n = ctx.store.get_tree(rel + "/")
        log(f"  pulled {n} data files of {dom}/{s} from the bucket")
        return f"pulled {n} files from the bucket"
    raise RuntimeError(f"data for {dom}/{s} are neither on this machine nor in the bucket")


def get_ds(ctx, dom, s):
    if ctx._ds_key != (dom, s):
        ctx._ds, ctx._ds_key = None, None
        gpu_free()
        trim_ram()
        ensure_data(ctx, dom, s)
        t0 = time.time()
        ctx._ds = DOMAINS[dom].load(ctx, s)
        ctx._ds_key = (dom, s)
        log(f"  loaded {dom}/{s} in {time.time() - t0:.0f} s (RSS {rss_gb():.1f} GB): pool {len(ctx._ds.pool['block']):,} items "
            f"in {ctx._ds.n_blocks:,} blocks; tests " + ", ".join(f"{t} {len(d['block']):,}" for t, d in ctx._ds.tests.items()))
    return ctx._ds


def eval_rel(name):
    return f"evals/{name}.npz"


def save_eval(ctx, name, evals):
    rel = eval_rel(name)
    path = ctx.store._lpath(rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrs = {f"{t}__{k}": np.asarray(v) for t, ev in evals.items() for k, v in ev.items()}
    np.savez(path + ".tmp.npz", **arrs)
    os.replace(path + ".tmp.npz", path)
    if not ctx.store.put(rel):
        raise RuntimeError(f"upload of {rel} failed")


def load_eval(ctx, name):
    rel = eval_rel(name)
    if not ctx.store.get(rel):
        raise FileNotFoundError(f"{rel} is missing (unit {name} has no saved evaluation)")
    out = {}
    with np.load(ctx.store._lpath(rel)) as z:
        for key in z.files:
            t, k = key.split("__")
            out.setdefault(t, {})[k] = z[key]
    return out


def unit_result(ctx, name):
    r = ctx.store.read_json(f"results/{name}.json")
    return (r or {}).get("result")


# ------------------------------------------------------------------------------------------------- data unit
def u_data(ctx, u):
    dom = DOMAINS[u.dom]
    rel = dom.data_rel(u.sys)
    root = os.path.join(ctx.work, *rel.split("/"))
    marker = os.path.join(root, "_DONE.json")
    source = "built here"
    if not os.path.exists(marker) and ctx.store.get(f"{rel}/_DONE.json"):
        ctx.store.get_tree(rel + "/")
        source = "pulled from the bucket"
    if os.path.exists(marker):
        summary = jload(marker, {})
        source = source if source != "built here" else "already on this machine"
    else:
        need = ctx.cfg["disk_need_gb"][u.dom]
        free = disk_free_gb(ctx.work)
        if free < need:
            raise RuntimeError(f"only {free:.0f} GB of disk free, {u.dom} needs about {need} GB while it is built")
        t0 = time.time()
        summary = dom.prepare(ctx, u.sys)
        summary = dict(summary or {}, build_seconds=time.time() - t0, disk_gb=dir_size_gb(root))
        jdump(summary, marker)
    n_up = 0
    if ctx.cfg["share_data_via_bucket"] and source == "built here":
        n_up = ctx.store.put_tree(rel)
        if not ctx.store.put(f"{rel}/_DONE.json"):
            raise RuntimeError("data were built but the completion marker could not be uploaded")
    return dict(source=source, summary=summary, uploaded_files=n_up, disk_gb=dir_size_gb(root),
                disk_free_gb=disk_free_gb(ctx.work))


# ------------------------------------------------------------------------------------------------- smoke unit
def _ds_small_tests(DS, n, seed=3):
    D2 = SimpleNamespace(**vars(DS))
    D2.tests = {}
    for t, d in DS.tests.items():
        m = len(d["block"])
        k = min(n, m)
        sel = np.sort(np.random.default_rng(seed).choice(m, k, replace=False))
        D2.tests[t] = {kk: (np.asarray(v)[sel] if (isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == m) else v)
                       for kk, v in d.items()}
    return D2


def _all_train_units_of(cfg, dom, s):
    return [u for u in plan_units(cfg) if u.kind == "train" and u.dom == dom and u.sys == s]


def u_smoke(ctx, u):
    """Technical gates on real data, measured speeds, and the projected hours of every unit of this system."""
    c = ctx.cfg
    dom = DOMAINS[u.dom]
    gates = []

    def gate(name, ok, detail=""):
        gates.append(dict(name=name, ok=bool(ok), detail=detail))
        log(f"    gate {'ok  ' if ok else 'FAIL'} {name}: {detail}")

    t0 = time.time()
    DS = get_ds(ctx, u.dom, u.sys)
    t_load = time.time() - t0
    P = DS.pool
    n_pool = len(P["block"])
    gate("training pool is not empty", n_pool > 0, f"{n_pool:,} items, {DS.n_blocks:,} blocks")
    for t, d in DS.tests.items():
        gate(f"test set {t} is not empty", len(d["block"]) > 0, f"{len(d['block']):,} items")
    gate("selection set is not empty", len(DS.sel["block"]) > 0, f"{len(DS.sel['block']):,} items")
    pat = np.asarray(P["pat"][: min(n_pool, 200_000)])
    gate("patterns are int64 with 3 levels", pat.dtype == np.int64 and pat.ndim == 2 and pat.shape[1] == 3, f"{pat.dtype} {pat.shape}")
    distinct = [int(len(np.unique(pat[:, k]))) for k in range(3)]
    gate("ladder gets coarser (distinct G1 >= G2 >= G3)", distinct[0] >= distinct[1] >= distinct[2], f"distinct in sample {distinct}")
    for t, d in DS.tests.items():
        cm = np.asarray(d["ctrlm"])
        gate(f"controls of {t} are finite", np.isfinite(cm).all(), f"shape {cm.shape}")
    # nesting: a G1 witness implies G2 and G3 witnesses (the levels are coarsenings of each other)
    big = planned_sizes(c, u.dom, u.sys)[-1]
    idx_big = subset_idx(dom, DS, big)
    cnt = train_counts(DS, idx_big, DS.id_test)
    has1 = cnt[:, 0] > 0
    nest = float(((cnt[has1, 1] > 0) & (cnt[has1, 2] > 0)).mean()) if has1.any() else 1.0
    gate("granularity levels are nested (>= 99%)", nest >= 0.99, f"{100 * nest:.2f}% of items with a G1 witness also have G2 and G3 witnesses")
    cnt_o = train_counts(DS, idx_big, DS.primary_ood)
    share = {t: {LEVELS[k]: float((cc[:, k] > 0).mean()) for k in range(3)}
             for t, cc in ((DS.id_test, cnt), (DS.primary_ood, cnt_o))}
    log(f"    note: share of test items with a witness at the largest size: {share}")
    # speeds of every model used for this system
    small = planned_sizes(c, u.dom, u.sys)[0]
    idx_small = subset_idx(dom, DS, small)
    D2 = _ds_small_tests(DS, c["smoke"]["eval_items"][u.dom])
    sps, ips, losses, evals, vram = {}, {}, {}, {}, {}
    for mk in model_keys(c, u.dom, u.sys):
        ctx.log_every = 25
        steps = c["smoke"]["steps"][mk]
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            model, info = dom.train(ctx, DS, idx_small, mk, 0, steps, f"smoke {u.dom}/{u.sys}/{mk}", (None, None))
        finally:
            ctx.log_every = 500
        curve = [v for _, v in info["loss_curve"]]
        sps[mk] = float(info["steps_per_s_warm"])
        losses[mk] = curve
        gate(f"{mk}: training loss falls", len(curve) >= 2 and curve[-1] < 0.9 * curve[0],
             f"loss {curve[0]:.4f} -> {curve[-1]:.4f} over {steps} steps" if curve else "no loss recorded")
        ips[mk] = {}
        for t in DS.tests:
            t1 = time.time()
            ev = dom.evaluate(ctx, D2, model, t)
            dt = time.time() - t1
            n = len(D2.tests[t]["block"])
            ips[mk][t] = n / max(dt, 1e-9)
            ok = all(len(v) == n for v in ev.values()) and all(np.isfinite(np.asarray(v, float)).all() for v in ev.values())
            gate(f"{mk}: evaluation on {t} returns finite per-item arrays", ok, f"{n} items in {dt:.1f} s, mean error {float(np.mean(ev['err'])):.3f}")
            evals[(mk, t)] = ev
        vram[mk] = vram_gb()
        del model
        gpu_free()
    # dry run of every analysis on the smoke outputs (catches shape and type errors before hours of training)
    ev = evals[("S", DS.primary_ood)]
    T = D2.tests[DS.primary_ood]
    cnt_s = train_counts(DS, idx_small, T["pat"])
    y = ev["bin"].astype(float) if DS.binary else np.log(ev["err"] + 0.01)
    for name, fn in (
        ("witness regression (H2) runs", lambda: witness_glm(y, cnt_s, T["ctrlm"], T["block"], DS.binary, n_boot=3, max_n=20_000)),
        ("coverage test (H1) runs", lambda: coverage_test(_pool_blocks(DS, 400, 0)[0], np.asarray(T["pat"][:, 0]), n_orders=2)),
        ("error detection (H9) runs", lambda: auroc_compare({"witness": -np.log1p(cnt_s[:, 0]), "conf": -ev["conf"]}, ev["bin"], T["block"], n_boot=5)),
        ("curation (H7) runs", lambda: curation_select(ctx, DS, u.dom, "greedy", 5, 0, cand_cap=2_000)),
    ):
        try:
            fn()
            gate(name, True, "ok")
        except Exception as e:  # noqa: BLE001
            gate(name, False, f"{type(e).__name__}: {e}")
    # projection of every training unit of this system from the measured speeds
    rows = []
    mean_block = n_pool / max(DS.n_blocks, 1)
    for tu in _all_train_units_of(c, u.dom, u.sys):
        a = tu.args
        if a["mode"] == "curate":
            n_items = int(a["budget"] * mean_block)
        else:
            n_items = int(len(subset_idx(dom, DS, a["size"])))
        steps = dom.steps_for(ctx, n_items, a["mk"])
        t_train = steps / max(sps[a["mk"]], 1e-9)
        t_eval = sum(len(d["block"]) / max(ips[a["mk"]][t], 1e-9) for t, d in DS.tests.items())
        rows.append(dict(unit=tu.name, mode=a["mode"], mk=a["mk"], items=n_items, steps=steps,
                         hours=(t_train + t_eval) / 3600))
    by_mode = {}
    for r in rows:
        by_mode[r["mode"] + "/" + r["mk"]] = by_mode.get(r["mode"] + "/" + r["mk"], 0.0) + r["hours"]
    data_res = unit_result(ctx, f"data/{u.dom}/{u.sys}") or {}
    data_h = float((data_res.get("summary") or {}).get("build_seconds", 0.0)) / 3600
    out = dict(gates=gates, all_ok=all(g["ok"] for g in gates), load_seconds=t_load, steps_per_s=sps,
               eval_items_per_s=ips, smoke_loss=losses, vram_gb=vram, rss_gb=rss_gb(),
               witness_share_largest_size=share, distinct_patterns_sample=distinct,
               projection=dict(units=rows, hours_by_mode=by_mode, hours_training_total=float(sum(r["hours"] for r in rows)),
                               hours_data_build=data_h))
    jdump(out, ctx.store._lpath(f"results/smoke/{u.dom}/{u.sys}.partial.json"))
    if not out["all_ok"]:
        bad = [g for g in gates if not g["ok"]]
        raise GateFailed("; ".join(f"{g['name']} ({g['detail']})" for g in bad))
    return out


# ------------------------------------------------------------------------------------------------- deletion plan
def deletion_plan(ctx, DS, dom_name, level):
    """Pre-registered, deterministic choice of the patterns to delete (targets) and matched controls.
    Eligible: enough test items, at least min_train training witnesses, and at most max_train_frac of training items.
    Controls: for each target, the eligible pattern with the nearest log training count (not deleted)."""
    cd = ctx.cfg["deletion"]
    k = LEVELS.index(level)
    size = ctx.cfg[dom_name]["verdict_size"]
    idx = np.sort(subset_idx(DOMAINS[dom_name], DS, size))
    test = DEL_TEST[dom_name]
    tp = np.asarray(DS.tests[test]["pat"][:, k])
    ut, tc = np.unique(tp, return_counts=True)
    trc = witness_counts(np.asarray(DS.pool["pat"][idx, k]), ut)
    ok = (tc >= cd["min_test_items"][dom_name]) & (trc >= cd["min_train_items"]) & (trc <= cd["max_train_frac"] * len(idx))
    elig = np.where(ok)[0]
    rng = np.random.default_rng(cd["seed"] + k)
    n_t = min(cd["n_targets"], len(elig) // 2)
    tsel = np.sort(rng.choice(elig, n_t, replace=False)) if n_t else np.zeros(0, int)
    rest = list(np.setdiff1d(elig, tsel))
    csel = []
    for i in tsel:
        if not rest:
            break
        j = int(np.argmin([abs(np.log(trc[r]) - np.log(trc[i])) + 0.1 * abs(np.log(tc[r]) - np.log(tc[i])) for r in rest]))
        csel.append(rest.pop(j))
    csel = np.array(csel, int)
    return dict(level=level, size=size, test=test, n_train_items=int(len(idx)), n_eligible=int(len(elig)),
                shortfall=int(cd["n_targets"] - n_t),
                targets=[int(x) for x in ut[tsel]], controls=[int(x) for x in ut[csel]],
                target_train=[int(x) for x in trc[tsel]], target_test=[int(x) for x in tc[tsel]],
                control_train=[int(x) for x in trc[csel]], control_test=[int(x) for x in tc[csel]])


# ------------------------------------------------------------------------------------------------- curation
def _curation_sets(ctx, DS, dom_name, cand_cap=None):
    """Candidate blocks of the pool, their item indices, and the set of selection-set patterns each block covers.
    Objective (pre-registered): mass of the selection distribution covered, levels weighted equally."""
    cc = ctx.cfg["curation"]
    key = (dom_name, DS.system, cand_cap)
    if getattr(DS, "_cur_key", None) == key:
        return DS._cur
    cand = np.sort(subset_idx(DOMAINS[dom_name], DS, cc["candidate_size"][dom_name]))
    if cand_cap:
        cand = cand[:cand_cap]
    rank = np.asarray(DS.pool["rank"])[cand]
    order = np.argsort(rank, kind="stable")
    cand, rank = cand[order], rank[order]
    ub, start, nitems = np.unique(rank, return_index=True, return_counts=True)
    members = np.split(cand, start[1:])
    Pc = np.asarray(DS.pool["pat"][cand])
    S = np.asarray(DS.sel["pat"])
    lv = [LEVELS.index(L) for L in cc["levels"]]
    nu, offs, off = [], [], 0
    keys = []
    for j, k in enumerate(lv):
        u, cnt = np.unique(S[:, k], return_counts=True)
        nu.append(cnt / cnt.sum() / len(lv))
        i = np.searchsorted(u, Pc[:, k])
        i[i >= len(u)] = 0
        hit = u[i] == Pc[:, k]
        pos = np.repeat(np.arange(len(ub)), nitems)
        keys.append(pos[hit].astype(np.int64) * 10 ** 7 + off + i[hit])
        offs.append(off)
        off += len(u)
    nu = np.concatenate(nu)
    kk = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    bpos, pid = kk // 10 ** 7, kk % 10 ** 7
    cut = np.searchsorted(bpos, np.arange(len(ub) + 1))
    sets = [pid[cut[b]:cut[b + 1]] for b in range(len(ub))]
    level_of = np.concatenate([np.full(len(nu_k), j) for j, nu_k in enumerate(np.split(nu, offs[1:]))]) if len(nu) else np.zeros(0, int)
    G = SimpleNamespace(members=members, nitems=nitems, sets=sets, nu=nu, level_of=level_of, levels=[LEVELS[k] for k in lv],
                        n_blocks=len(ub))
    DS._cur_key, DS._cur = key, G
    return G


def _cov_by_level(G, blocks):
    cov = np.zeros(len(G.nu), bool)
    for b in blocks:
        cov[G.sets[b]] = True
    return {L: float(G.nu[(G.level_of == j) & cov].sum() * len(G.levels)) for j, L in enumerate(G.levels)}


def curation_select(ctx, DS, dom_name, method, budget, seed, cand_cap=None):
    G = _curation_sets(ctx, DS, dom_name, cand_cap)
    budget = min(int(budget), G.n_blocks)
    greedy, obj = greedy_curation(G.sets, G.nu, budget, seed=0)
    if method == "greedy":
        blocks = list(greedy)
    elif method == "random":  # random blocks until the same number of training items as the greedy choice
        target = int(G.nitems[greedy].sum())
        perm = np.random.default_rng(10_000 + seed).permutation(G.n_blocks)
        cum = np.cumsum(G.nitems[perm])
        blocks = list(perm[: int(np.searchsorted(cum, target)) + 1])
    else:
        raise ValueError(f"unknown curation method {method}")
    idx = np.concatenate([G.members[b] for b in blocks]) if blocks else np.zeros(0, np.int64)
    info = dict(method=method, budget=budget, n_blocks=len(blocks), n_items=int(len(idx)),
                greedy_items=int(G.nitems[greedy].sum()), coverage=_cov_by_level(G, blocks),
                coverage_greedy=_cov_by_level(G, greedy), coverage_objective=float(obj[-1]) if obj else 0.0,
                candidate_blocks=int(G.n_blocks), levels=G.levels)
    return idx, info


# ------------------------------------------------------------------------------------------------- training unit
def u_train(ctx, u):
    a = u.args
    dom = DOMAINS[u.dom]
    DS = get_ds(ctx, u.dom, u.sys)
    sel_info = {}
    if a["mode"] == "grid":
        idx = subset_idx(dom, DS, a["size"])
    elif a["mode"] == "delete":
        plan = deletion_plan(ctx, DS, u.dom, a["level"])
        idx = np.sort(subset_idx(dom, DS, a["size"]))
        k = LEVELS.index(a["level"])
        drop = np.isin(np.asarray(DS.pool["pat"][idx, k]), np.array(plan["targets"], np.int64))
        idx = idx[~drop]
        leak = int(np.isin(np.asarray(DS.pool["pat"][idx, k]), np.array(plan["targets"], np.int64)).sum())
        if leak:
            raise RuntimeError(f"deletion leak: {leak} items of target patterns are still in training")
        sel_info = dict(deleted_items=int(drop.sum()), deleted_frac=float(drop.mean()), n_targets=len(plan["targets"]),
                        leak_check_remaining=leak, plan=plan)
    elif a["mode"] == "curate":
        idx, sel_info = curation_select(ctx, DS, u.dom, a["method"], a["budget"], a["seed"])
    else:
        raise ValueError(a["mode"])
    idx = np.asarray(idx)
    if len(idx) == 0:
        raise RuntimeError("the training subset is empty")
    n_blocks_used = int(len(np.unique(np.asarray(DS.pool["rank"])[idx])))
    steps = dom.steps_for(ctx, len(idx), a["mk"])
    ck_rel = f"ckpt/{u.name}.pt"
    ck_local = ctx.store._lpath(ck_rel)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model, info = dom.train(ctx, DS, idx, a["mk"], a["seed"], steps, u.name, (ck_local, ck_rel))
    if not info["finished"]:
        return dict(incomplete=True, steps_done=info["steps_done"], steps=steps)
    evals, ev_sum = {}, {}
    for t in DS.tests:
        t0 = time.time()
        ev = dom.evaluate(ctx, DS, model, t)
        evals[t] = ev
        ev_sum[t] = dict(n=int(len(ev["err"])), mean_err=float(np.mean(ev["err"])), seconds=time.time() - t0,
                         share_bin=float(np.mean(ev["bin"])))
    save_eval(ctx, u.name, evals)
    m_rel = f"models/{u.name}.pt"
    os.makedirs(os.path.dirname(ctx.store._lpath(m_rel)), exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ctx.store._lpath(m_rel))
    ctx.store.put(m_rel)
    os.remove(ctx.store._lpath(m_rel))  # weights live in the bucket; keep local disk small
    if os.path.exists(ck_local):
        os.remove(ck_local)
    ctx.store.delete(ck_rel)
    del model
    gpu_free()
    return dict(mode=a["mode"], mk=a["mk"], size=a.get("size"), seed=a["seed"], n_items=int(len(idx)),
                n_blocks=n_blocks_used, steps=steps, steps_per_s=info["steps_per_s_warm"], train_seconds=info["seconds"],
                final_loss=info["loss_curve"][-1][1] if info["loss_curve"] else None, loss_curve=info["loss_curve"],
                n_params=info["n_params"], vram_peak_gb=vram_gb(), tests=ev_sum, selection=sel_info)


# ------------------------------------------------------------------------------------------------- runner
def _exception_diagnosis(e, tb, ctx):
    msg = f"{type(e).__name__}: {e}"
    low = (msg + tb[-2000:]).lower()
    rules = [
        ("cuda out of memory" in low or "outofmemoryerror" in low,
         "GPU memory ran out.", "Lower the batch size of this domain in CFG (train.batch), or the eval batch; the other units continue."),
        ("ram guard" in low or "memoryerror" in low or "cannot allocate memory" in low,
         "System RAM would have passed the 26 GB guard.", "Lower max_test_items or the size grid of this domain; check the RSS numbers in the record."),
        ("no space left" in low or "of disk free" in low,
         "Disk is full.", "Delete local downloads (WORK/downloads) or run on a fresh machine; finished results are in the bucket."),
        (any(s in low for s in ("urlopen", "http error", "connection", "timed out", "temporary failure", "name or service")),
         "A download failed (network or server).", "Run the notebook again: downloads resume and the unit is retried."),
        ("only" in low and "games found" in low,
         "Lichess returned too few games for this variant.", "Check the monthly list in the log; lower chess.n_games for this system."),
        ("floatingpointerror" in low or "loss became" in low,
         "Training diverged (loss not finite).", "Lower the learning rate of this model in CFG; the error record holds the step."),
        ("gatefailed" in low,
         "A technical check of the smoke stage failed on real data.", "Read the failed gate below: it names the array or measurement that is wrong."),
        ("deletion leak" in low,
         "Items of a deleted pattern were still in training.", "A pattern-hashing bug; check that patterns are int64 in the pool."),
        ("is missing" in low and "evals/" in low,
         "An evaluation file another unit should have written is not in the bucket.", "Check that unit's record; delete its result json to rerun it."),
        ("huggingface" in low or "bucket" in low,
         "The Hugging Face bucket refused a call.", "Check the token has write access to the bucket and that huggingface_hub >= 1.5 is installed."),
    ]
    hits = [dict(meaning=m, next_step=n) for cond, m, n in rules if cond]
    return dict(message=msg, likely=hits or [dict(meaning="No known pattern; read the traceback.", next_step="See the last frames below.")],
                rss_gb=rss_gb(), vram_peak_gb=vram_gb(), disk_free_gb=disk_free_gb(ctx.work))


UNIT_FUNCS = {}  # filled after the analysis module defines its units


def run_unit(ctx, u, attempt):
    log(f"=== unit {u.name} (attempt {attempt}) on {ctx.host}")
    t0 = time.time()
    status = "ok"
    try:
        out = UNIT_FUNCS[u.kind](ctx, u)
        if isinstance(out, dict) and out.get("incomplete"):
            log(f"  {u.name}: paused at the session deadline ({out.get('steps_done')}/{out.get('steps')} steps); resumes next session")
            return "paused"
        rec = dict(unit=u.name, kind=u.kind, status="ok", host=ctx.host, attempt=attempt, seconds=time.time() - t0,
                   finished_at=time.strftime("%Y-%m-%d %H:%M:%S"), rss_gb_end=rss_gb(), result=out,
                   analysis_version=ANALYSIS_VERSION)
        if not ctx.store.write_json(f"results/{u.name}.json", rec):
            raise RuntimeError("the result could not be uploaded to the bucket")
        if os.path.exists(ctx.store._lpath(f"results/{u.name}.error.json")):
            ctx.store.delete(f"results/{u.name}.error.json")
        log(f"  {u.name}: done in {(time.time() - t0) / 60:.1f} min")
    except Exception as e:  # noqa: BLE001
        status = "error"
        tb = traceback.format_exc()
        log(f"  {u.name}: FAILED - {type(e).__name__}: {e}")
        rec = dict(unit=u.name, kind=u.kind, status="error", host=ctx.host, attempt=attempt, seconds=time.time() - t0,
                   permanent=isinstance(e, GateFailed), session=ctx.session, code=ctx.code,
                   error_type=type(e).__name__, error=str(e)[:4000],
                   traceback=tb[-12000:], diagnosis=_exception_diagnosis(e, tb, ctx),
                   failed_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        part = ctx.store._lpath(f"results/smoke/{u.dom}/{u.sys}.partial.json")
        if u.kind == "smoke" and os.path.exists(part):
            rec["smoke_measurements"] = jload(part)
        ctx.store.write_json(f"results/{u.name}.error.json", rec)
    finally:
        ctx.claims.release(u.name)
        gpu_free()
        trim_ram()
    return status


ANALYSIS_VERSION = 2   # 2: monotone logistic fitter, regressions with < 30 errors marked not estimable
ANALYSIS_KINDS = ("analysis/", "deletion_analysis/", "curation_analysis/")


def _stale_analyses(ctx, done):
    """Analysis results written by an older analysis version. They are recomputed from the stored evaluations
    (minutes each); no model is retrained."""
    if not hasattr(ctx, "_checked_analysis"):
        ctx._checked_analysis = {}
    stale = set()
    for name in done:
        if not name.startswith(ANALYSIS_KINDS):
            continue
        v = ctx._checked_analysis.get(name)
        if v is None:
            r = ctx.store.read_json(f"results/{name}.json") or {}
            v = ctx._checked_analysis[name] = int(r.get("analysis_version", 1))
        if v < ANALYSIS_VERSION:
            stale.add(name)
    return stale


def scan_state(ctx):
    files = ctx.store.list("results/")
    done = {f[len("results/"):-len(".json")] for f in files if f.endswith(".json") and not f.endswith(".error.json")}
    errs = {f[len("results/"):-len(".error.json")] for f in files if f.endswith(".error.json")}
    return done - _stale_analyses(ctx, done), errs


def run_all(ctx):
    """Takes units in priority order until the session deadline or until nothing is left that this machine can do."""
    c = ctx.cfg
    units = plan_units(c)
    ctx.store.write_json("reports/plan.json", [dict(name=u.name, kind=u.kind, deps=u.deps, args=u.args) for u in units])
    ran, idle_since = [], None
    while True:
        left_min = (ctx.deadline - time.time()) / 60
        if left_min < c["min_minutes_to_start_unit"]:
            log(f"session deadline near ({left_min:.0f} min left): stopping; the next session continues")
            break
        done, errs = scan_state(ctx)
        pick, waiting, dead = None, 0, set()   # dead = failed for good, or depends on something that did
        for u in units:
            if u.name in done:
                continue
            if any(d in dead for d in u.deps):
                dead.add(u.name)
                continue
            attempt = 1
            if u.name in errs:
                er = ctx.store.read_json(f"results/{u.name}.error.json", fresh=True) or {}
                same_code = er.get("code") == ctx.code
                if er.get("session") != ctx.session and not (er.get("permanent") and same_code):
                    attempt = 1  # a new session (or new code) retries failures from earlier sessions once more
                elif (er.get("permanent") and same_code) or er.get("attempt", 1) >= c["max_attempts"]:
                    dead.add(u.name)
                    continue
                else:
                    attempt = er.get("attempt", 1) + 1
            if any(d not in done for d in u.deps):
                waiting += 1
                continue
            h = ctx.claims.holder(u.name)
            if h and h.get("host") != ctx.host:
                waiting += 1
                continue
            if ctx.claims.try_claim(u.name, attempt):
                pick = (u, attempt)
                break
        if pick is None:
            if waiting == 0:
                log(f"nothing left to run here ({len(done)} units done; {len(dead)} failed for good or blocked by a failure)")
                break
            idle_since = idle_since or time.time()
            if time.time() - idle_since > c["idle_wait_min"] * 60:
                log(f"{waiting} units wait on work running elsewhere; stopping after {c['idle_wait_min']} min idle")
                break
            log(f"{waiting} units wait on other machines; checking again in 5 min")
            time.sleep(300)
            continue
        idle_since = None
        u, attempt = pick
        st = run_unit(ctx, u, attempt)
        ran.append((u.name, st))
        if st == "ok" and hasattr(ctx, "_checked_analysis"):
            ctx._checked_analysis[u.name] = ANALYSIS_VERSION
        if st == "paused":
            break
        if u.kind in ("analysis", "deletion_analysis", "curation_analysis", "smoke", "cand", "closure"):
            try:
                build_scoreboard(ctx)
                if u.kind in ("cand", "closure"):
                    build_candidate_board(ctx)
            except Exception as e:  # noqa: BLE001
                log(f"  (scoreboard refresh failed: {e})")
    return ran


# ======================================================================================================
# ANALYSIS UNITS: every hypothesis test of one system, with a sweep over sizes, seeds, test sets and model sizes,
# and a rule-based diagnosis of every result (each rule shows the measured number and its threshold).
# ======================================================================================================
def _pool_blocks(DS, max_blocks, seed):
    """Patterns of each pool block (one list per level). At most max_blocks blocks (random, seeded)."""
    rank = np.asarray(DS.pool["rank"])
    nb = DS.n_blocks
    keep = np.arange(nb) if nb <= max_blocks else np.sort(np.random.default_rng(seed).choice(nb, max_blocks, replace=False))
    if nb <= max_blocks:
        items = np.argsort(rank, kind="stable")
    else:
        m = np.zeros(nb, bool)
        m[keep] = True
        items = np.where(m[rank])[0]
        items = items[np.argsort(rank[items], kind="stable")]
    r = rank[items]
    _, start = np.unique(r, return_index=True)
    P = np.asarray(DS.pool["pat"][items])
    return [np.split(P[:, k], start[1:]) for k in range(3)]


def _count_tables(DS, idx):
    P = np.asarray(DS.pool["pat"][np.sort(np.asarray(idx))])
    return [np.unique(P[:, k], return_counts=True) for k in range(3)]


def _lookup(tabs, q):
    out = np.zeros((len(q), 3), np.int64)
    for k, (u, c) in enumerate(tabs):
        i = np.searchsorted(u, q[:, k])
        i[i >= len(u)] = 0
        hit = u[i] == q[:, k]
        out[:, k] = np.where(hit, c[i], 0)
    return out


def _y(ev, binary):
    return ev["bin"].astype(float) if binary else np.log(ev["err"].astype(float) + 0.01)


def _check(name, measured, threshold, triggered, meaning, next_step):
    return dict(check=name, measured=measured, threshold=threshold, triggered=bool(triggered), meaning=meaning,
                next_step=next_step)


# ------------------------------------------------------------------------------------------------- diagnoses
def diagnose_h1(r):
    ch = []
    err = np.abs(np.array(r["err_game"], float))
    sd = np.array(r["diag"]["pred_bootstrap_sd"], float)
    inside = np.array([m <= r["eval_limit_blocks"] for m in r["sizes"]])
    z = float(np.max((err / np.maximum(sd, 1e-9))[inside])) if inside.any() else float("nan")
    ch.append(_check("error is within the noise of estimating q", z, "max |error|/bootstrap SD <= 2", z <= 2,
                     "The formula is as good as half of the blocks can make it; the 0.03 tolerance is tighter than the data allow.",
                     "More blocks (larger data unit) or report the bootstrap band instead of a fixed tolerance."))
    dec = r["diag"]["error_by_q_decile_at_worst"]
    tot = sum(abs(v) for v in dec.values()) or 1e-12
    unseen = abs(dec.get("unseen_in_A", 0.0)) / tot
    ch.append(_check("error comes from patterns never seen in the estimation half", unseen, "share > 0.5", unseen > 0.5,
                     "Missing mass: patterns with q=0 in half A still appear in half B, so the formula under-predicts.",
                     "Add a Good-Turing correction for unseen mass, or use more blocks for estimation."))
    low = sum(abs(v) for k, v in dec.items() if k in ("q_decile_0", "q_decile_1", "q_decile_2")) / tot
    ch.append(_check("error comes from the rarest seen patterns", low, "share > 0.5", low > 0.5,
                     "Rare patterns dominate the error; their q is estimated from very few blocks.",
                     "More estimation blocks; compare with the plug-in column to see the size of the estimation effect."))
    ch.append(_check("unbiased vs plug-in estimate", dict(unbiased=r["max_abs_err"], plugin=r.get("max_abs_err_plugin")),
                     "-", False, "How much of the error is estimation bias (plug-in minus unbiased).", "-"))
    clus = r["diag"]["within_block_clustering"]
    mv = float(np.max(np.abs(np.array(r["err_move"], float))[inside])) if inside.any() else float("nan")
    ch.append(_check("patterns cluster inside blocks (game-level vs move-level formula)", dict(clustering=clus, max_err_move=mv),
                     "clustering > 1.5 and move-level error > 2x game-level", (clus or 0) > 1.5 and mv > 2 * r["max_abs_err"],
                     "Items of one block repeat patterns; the move-level formula over-counts. This supports the block-level formula.",
                     "Nothing to fix; report both formulas."))
    ch.append(_check("enough blocks", r["n_blocks"], ">= 200", r["n_blocks"] < 200,
                     "Too few blocks to estimate q and test the formula.", "Raise the data size of this system."))
    return ch


def diagnose_h2(cell_fits, sweep_rows, alpha):
    ch = []
    f0 = cell_fits[0]
    if f0.get("skipped"):
        ch.append(_check("witness counts vary", f0.get("dropped_constant_levels"), "at least one level varies", True,
                         "Every test item has the same witness count at every level: there is nothing to regress on.",
                         "Use a test set with unseen patterns or a smaller training size."))
        return ch
    coef_sum = sum(f0["coefs"].values())
    mde = max(f0["diag"]["min_detectable_coef"].values())
    ch.append(_check("power: effect larger than the minimum detectable effect", dict(coef_sum=coef_sum, mde=mde),
                     "|sum of coefs| > largest MDE", abs(coef_sum) <= mde,
                     "Underpowered: too few items or too little variation in counts to detect an effect of this size.",
                     "Pool seeds, use a larger test set, or move the verdict cell to a smaller training size."))
    ch.append(_check("direction: more witnesses -> fewer errors", coef_sum, "< 0", coef_sum >= 0,
                     "Wrong sign: common patterns are harder here (confounding by difficulty), or controls are missing.",
                     "Read the strata table: if the sign flips within strata, a difficulty control is missing."))
    me = f0["mean_err"]
    if f0["binary"]:
        ch.append(_check("error rate away from floor and ceiling", me, "0.01 < rate < 0.99", not (0.01 < me < 0.99),
                         "Almost every item is right (or wrong); a logistic fit has little to explain.",
                         "Use a harder test set or a smaller training size for the verdict."))
    so = f0["diag"]["closure_split"]["share_outside"]
    ch.append(_check("test items outside the closure at the effective level", so, "0.01 <= share <= 0.99", not (0.01 <= so <= 0.99),
                     "Almost all items are inside (or outside) the closure, so witness counts barely vary where it matters.",
                     "Use the OOD test set or a smaller training size."))
    vif = [v for v in f0["diag"]["vif"] if v is not None and np.isfinite(v)]
    ch.append(_check("collinearity between levels", max(vif) if vif else None, "max VIF <= 10", bool(vif) and max(vif) > 10,
                     "The three levels move together; the joint test still works but per-level coefficients are unstable.",
                     "Read the single-level AIC table; it is robust to collinearity."))
    pnc = f0.get("p_no_controls")
    if pnc is not None:
        ch.append(_check("controls absorb the effect", dict(p_with=f0["p_all"], p_without=pnc), "p_without < alpha <= p_with",
                         pnc < alpha <= f0["p_all"],
                         "Without controls the counts predict errors; with controls they do not: the effect is explained by piece type, "
                         "move length, rain, etc.", "Report as a negative result; check which control absorbs it (strata table)."))
    ps = [f["p_all"] for f in cell_fits if not f.get("skipped")]
    ch.append(_check("replicates across seeds", ps, f"p < {alpha} in >= 2 seeds", sum(p < alpha for p in ps) < min(2, len(ps)),
                     "The effect appears in one seed only: it is fragile.", "Look at the sweep table across sizes."))
    other = [r for r in sweep_rows if r.get("p_all") is not None]
    if other:
        n_pass = sum((r["p_all"] < alpha) and (r.get("coef_sum", 0) < 0) for r in other)
        ch.append(_check("holds elsewhere in the sweep (sizes x tests x seeds x models)", f"{n_pass}/{len(other)}", "majority",
                         n_pass < len(other) / 2, "The effect depends on where it is measured.",
                         "Read the sweep table: which sizes or tests carry it."))
    st = f0["diag"]["strata"]
    if st:
        sp = sum(v["p"] < alpha for v in st.values())
        ch.append(_check("strata with a significant effect", f"{sp}/{len(st)}", "-", False,
                         "How widely the effect holds across piece types / clusters / reaction classes.", "-"))
    return ch


def diagnose_h9(r, degenerate):
    ch = []
    a = r["auroc"]
    w = a.get("witness")
    ch.append(_check("witness AUROC above chance", w, "> 0.55", (w or 0) <= 0.55,
                     "Witness counts do not rank errors at all on this test set.", "Check H2 for this cell; if H2 holds, errors are rare."))
    for k, d in r.get("diff_vs_witness", {}).items():
        if k in degenerate:
            continue
        ch.append(_check(f"witness beats {k}", d, "CI lower bound > 0", d["ci95"][0] <= 0,
                         f"{k} detects errors as well or better than witness counts.",
                         "Report the combined score (witness + confidence) as the practical detector."))
    if "combined_auroc" in r:
        ch.append(_check("witness adds to confidence", dict(conf=a.get("conf"), combined=r["combined_auroc"]),
                         "combined > confidence + 0.01", r["combined_auroc"] <= (a.get("conf") or 0) + 0.01,
                         "Counts carry no information beyond the model's own confidence.", "-"))
    return ch


def diagnose_h3(r):
    ch = [_check("enough cells", r["n"], ">= 6", r["n"] < 6, "Too few cells for a rank correlation.", "Wait for more systems.")]
    ch.append(_check("coverage varies across cells", r.get("coverage_range"), "range > 0.1", (r.get("coverage_range") or 0) <= 0.1,
                     "All cells have nearly the same coverage; rank correlation is noise.", "Include the OOD test sets."))
    ch.append(_check("holds within a data size (partial)", r.get("rho_within_size"), ">= 0.5", (r.get("rho_within_size") or 0) < 0.5,
                     "The correlation is carried by data size alone (more data -> more coverage and less error).",
                     "Report the within-size correlation as the stricter test."))
    return ch


def diagnose_h2b(arm, pass_mark):
    ch = []
    ch.append(_check("enough eligible patterns", dict(targets=len(arm["plan"]["targets"]), shortfall=arm["plan"]["shortfall"]),
                     "20 targets", arm["plan"]["shortfall"] > 0, "Fewer patterns met the eligibility rule than planned.",
                     "Lower min_test_items for this domain."))
    b = arm["before_target"]
    ch.append(_check("ceiling: targets already wrong before deletion", b, "< 0.8 (binary)", arm["binary"] and b >= 0.8,
                     "Error on target items is near 1 before deletion, so it cannot rise.", "Choose targets with lower baseline error."))
    ch.append(_check("training noise (control patterns move)", arm["control_ratio"], "0.8 .. 1.25",
                     not (0.8 <= arm["control_ratio"] <= 1.25),
                     "Errors on patterns that were NOT deleted changed a lot: seed-to-seed noise is large.", "Add seeds."))
    ch.append(_check("coarser witnesses remain after deletion", arm["coarser_witness_median"], "-", arm["level"] == "G1"
                     and arm["coarser_witness_median"].get("G2", 0) > 0 and arm["est"] < pass_mark,
                     "The model still sees the same move/regime at the coarser level; if the effective level is G2, "
                     "deleting G1 should not hurt (that is H2c, not a failure of the theory).", "Compare with the G2 arm."))
    ch.append(_check("side effects on other items", arm["other_ratio"], "0.9 .. 1.1", not (0.9 <= arm["other_ratio"] <= 1.1),
                     "Deleting the targets changed errors everywhere (less data overall).", "The DiD against controls corrects this."))
    return ch


def diagnose_h7(b):
    ch = []
    gain = {L: b["cov_greedy"][L] - b["cov_random"][L] for L in b["cov_greedy"]}
    ch.append(_check("greedy covers more of the target distribution", gain, "gain > 0.02 at some level",
                     max(gain.values()) <= 0.02, "The objective does not separate greedy from random at this budget.",
                     "Use a smaller budget or a finer level."))
    ch.append(_check("coverage gain turns into lower error", dict(effect=b["est"], cov_gain=max(gain.values())),
                     "effect > 0 when coverage gain > 0.02", max(gain.values()) > 0.02 and b["est"] <= 0,
                     "More coverage did not help: the covered patterns are not what limits the model here.",
                     "Check the effective level (H2c) and curate at that level."))
    ch.append(_check("effect larger than seed noise", dict(effect=b["est"], seed_sd=b["seed_sd"]), "|effect| > 2 x seed SD",
                     abs(b["est"]) <= 2 * b["seed_sd"], "Seed-to-seed spread is as large as the effect.", "Add seeds."))
    ch.append(_check("equal training size", dict(greedy=b["items_greedy"], random=b["items_random"]), "within 5%",
                     abs(b["items_greedy"] - b["items_random"]) > 0.05 * max(b["items_greedy"], 1),
                     "The two arms did not get the same number of items.", "Check the random arm's block draw."))
    return ch


def checks_md(ch):
    rows = sorted(ch, key=lambda c: not c["triggered"])
    return md_table([dict(flag="**YES**" if c["triggered"] else "no", check=c["check"], measured=_short(c["measured"]),
                          threshold=c["threshold"], meaning=c["meaning"], next=c["next_step"]) for c in rows],
                    ["flag", "check", "measured", "threshold", "meaning", "next"])


def _short(v):
    if isinstance(v, dict):
        return "; ".join(f"{k}={_fmt(x) if not isinstance(x, dict) else _short(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return _fmt([float(x) if isinstance(x, (int, float, np.floating)) else x for x in v][:12])
    return _fmt(v)


# ------------------------------------------------------------------------------------------------- analysis unit
def u_analysis(ctx, u):
    c = ctx.cfg
    A = c["analysis"]
    dom, s = u.dom, u.sys
    D = DOMAINS[dom]
    DS = get_ds(ctx, dom, s)
    mks = ["S"] + (["M"] if u.args["stage"] == "SM" else [])
    sizes = planned_sizes(c, dom, s)
    vsize = c[dom]["verdict_size"]
    alpha = A["alpha"]
    tests = list(DS.tests)
    log(f"  analysis {dom}/{s}/{u.args['stage']}: loading evaluations")
    EV = {}
    for mk in mks:
        for size in sizes:
            for seed in c["seeds"][mk]:
                EV[(mk, size, seed)] = load_eval(ctx, grid_name(dom, s, mk, size, seed))
    tabs = {size: _count_tables(DS, subset_idx(D, DS, size)) for size in sizes}
    counts = {(size, t): _lookup(tabs[size], np.asarray(DS.tests[t]["pat"])) for size in sizes for t in tests}
    out = dict(domain=dom, system=s, stage=u.args["stage"], tests=tests, sizes=sizes, verdict_size=vsize,
               primary_test=DS.primary_ood, binary=DS.binary)
    # ---------------- H1: coverage formula, every test set and level
    log("  H1 coverage")
    blocks = _pool_blocks(DS, A["h1_max_blocks"], 0)
    h1 = {}
    for t in tests:
        tp = np.asarray(DS.tests[t]["pat"])
        for k, L in enumerate(LEVELS):
            r = coverage_test(blocks[k], tp[:, k], n_orders=A["h1_orders"], seed=k, tol=A["h1_tol"])
            r["checks"] = diagnose_h1(r)
            h1[f"{t}/{L}"] = r
    h1t = {}  # secondary: estimate on the earlier half of the blocks, predict the later half (drift)
    tp = np.asarray(DS.tests[DS.primary_ood]["pat"])
    for k, L in enumerate(LEVELS):
        r = coverage_test(blocks[k], tp[:, k], n_orders=A["h1_orders"], seed=k, tol=A["h1_tol"], split="ordered")
        h1t[f"{DS.primary_ood}/{L}"] = dict(max_abs_err=r["max_abs_err"], pass_=r["pass_"], max_abs_err_plugin=r["max_abs_err_plugin"],
                                            missing_mass=r["missing_mass_from_A"])
    out["H1_ordered_split"] = h1t
    out["H1"] = dict(pass_=all(r["pass_"] for r in h1.values()), cells=h1,
                     worst=max(h1, key=lambda key: h1[key]["max_abs_err"] if h1[key]["max_abs_err"] is not None else -1))
    # ---------------- H2 sweep: every model x size x seed x test
    log("  H2 witness regressions (sweep)")
    sweep = []
    for (mk, size, seed), ev in EV.items():
        for t in tests:
            T = DS.tests[t]
            f = witness_glm(_y(ev[t], DS.binary), counts[(size, t)], T["ctrlm"], T["block"], DS.binary,
                            n_boot=A["h2_boot_sweep"], seed=seed, max_n=A["h2_max_n"])
            sweep.append(dict(mk=mk, size=size, seed=seed, test=t, n=f["n"], mean_err=f["mean_err"], p_all=f.get("p_all"),
                              coef_sum=sum(f["coefs"].values()) if "coefs" in f else None,
                              G1=f.get("coefs", {}).get("G1"), G2=f.get("coefs", {}).get("G2"), G3=f.get("coefs", {}).get("G3"),
                              eff=f.get("effective_level"), share_outside=f.get("diag", {}).get("closure_split", {}).get("share_outside"),
                              dropped=",".join(f.get("dropped_constant_levels", [])), pr2_gain=f.get("diag", {}).get("pseudo_r2_gain"),
                              skipped=f.get("skipped", "")))
    # ---------------- H2 verdict cell (pre-registered): primary test, verdict size, small model, all seeds
    log("  H2 verdict cell")
    t = DS.primary_ood
    T = DS.tests[t]
    cell = []
    for seed in c["seeds"]["S"]:
        ev = EV[("S", vsize, seed)][t]
        f = witness_glm(_y(ev, DS.binary), counts[(vsize, t)], T["ctrlm"], T["block"], DS.binary, n_boot=A["h2_boot"],
                        seed=seed, max_n=A["h2_max_n"], strata=T["strata"], alpha=alpha)
        if not f.get("skipped"):
            f0 = witness_glm(_y(ev, DS.binary), counts[(vsize, t)], None, T["block"], DS.binary, n_boot=0, seed=seed,
                             max_n=A["h2_max_n"])
            f["p_no_controls"] = f0.get("p_all")
            if not DS.binary:  # robustness: the top-10% error label with a logistic fit
                fb = witness_glm(ev["bin"].astype(float), counts[(vsize, t)], T["ctrlm"], T["block"], True, n_boot=0,
                                 seed=seed, max_n=A["h2_max_n"])
                f["p_binary_label"] = fb.get("p_all")
        cell.append(f)
    ok_seeds = [(not f.get("skipped")) and f["p_all"] < alpha and sum(f["coefs"].values()) < 0 for f in cell]
    need = min(2, len(cell))
    h2_pass = sum(ok_seeds) >= need
    out["H2"] = dict(pass_=h2_pass, seeds_passing=int(sum(ok_seeds)), seeds=len(cell), need=need, test=t, size=vsize,
                     fits=cell, sweep=sweep, checks=diagnose_h2(cell, sweep, alpha))
    # ---------------- H2c effective level (mode over seeds)
    effs = [f.get("effective_level") for f in cell if f.get("effective_level")]
    eff = max(set(effs), key=effs.count) if effs else None
    out["H2c"] = dict(effective_level=eff, per_seed=effs, pass_=(eff in ("G1", "G2")) if dom == "chess" else None,
                      aic=[f.get("aic") for f in cell], aic_controls_only=[f.get("aic_controls_only") for f in cell],
                      drop_one_p=[f.get("drop_one_p") for f in cell])
    k_eff = LEVELS.index(eff) if eff else 0
    # ---------------- H3 cells: coverage at the effective level vs error, every model x size x test
    cells = []
    for mk in mks:
        for size in sizes:
            for t in tests:
                errs = [float(np.mean(EV[(mk, size, sd)][t]["err"])) for sd in c["seeds"][mk]]
                cov = (counts[(size, t)] > 0).mean(0)
                cells.append(dict(system=s, mk=mk, size=size, test=t, mean_err=float(np.mean(errs)), err_sd=float(np.std(errs)),
                                  coverage_eff=float(cov[k_eff]), coverage=dict(zip(LEVELS, map(float, cov)))))
    out["H3_cells"] = cells
    sp = spearman_boot([x["coverage_eff"] for x in cells], [-x["mean_err"] for x in cells])
    out["H3_system"] = sp
    # ---------------- H9 error detection at the verdict cell
    log("  H9 error detection")
    evs = [EV[("S", vsize, sd)][t] for sd in c["seeds"]["S"]]
    cnt = counts[(vsize, t)]
    label = evs[0]["bin"].astype(bool)
    scores = {"witness": -np.log1p(cnt[:, k_eff]).astype(float), "witness_all_levels": -np.log1p(cnt).sum(1).astype(float)}
    if DS.binary:
        scores["conf"] = -evs[0]["conf"].astype(float)
        pids = np.stack([e["pid"] for e in evs], 1)
        scores["ensemble"] = np.array([len(set(row)) for row in pids], float) - 1
    else:
        scores["ensemble"] = np.stack([e["pid"] for e in evs], 1).std(1).astype(float)
    degenerate = [k for k, v in scores.items() if len(np.unique(v)) < 2]
    h9 = auroc_compare(scores, label, T["block"], n_boot=A["h9_boot"])
    if "conf" in scores:  # does the witness count add to the model's confidence? fit on half, score on the other half
        rng = np.random.default_rng(0)
        half = rng.random(len(label)) < 0.5
        Xc = np.stack([scores["conf"], scores["witness"]], 1)
        Xc = (Xc - Xc[half].mean(0)) / (Xc[half].std(0) + 1e-9)
        b, _, _ = _logit_fit(np.hstack([np.ones((half.sum(), 1)), Xc[half]]), label[half].astype(float))
        h9["combined_auroc"] = auroc(np.hstack([np.ones(((~half).sum(), 1)), Xc[~half]]) @ b, label[~half])
        h9["combined_coefs"] = dict(intercept=float(b[0]), conf=float(b[1]), witness=float(b[2]))
        h9["conf_auroc_same_half"] = auroc(scores["conf"][~half], label[~half])   # like-for-like reference
    beats = [d["ci95"][0] > 0 for k, d in h9.get("diff_vs_witness", {}).items() if k not in degenerate and k != "witness_all_levels"]
    out["H9"] = dict(pass_=bool(beats) and all(beats), test=t, size=vsize, degenerate_scores=degenerate, **h9,
                     checks=diagnose_h9(h9, degenerate + ["witness_all_levels"]))
    # ---------------- write the system report
    md = system_report_md(out)
    rel = f"reports/systems/{dom}_{s}_{u.args['stage']}.md"
    atomic_write_bytes(ctx.store._lpath(rel), md.encode())
    ctx.store.put(rel)
    out["report"] = rel
    return out


def system_report_md(o):
    L = [f"# {o['domain']} / {o['system']}: hypothesis tests (stage {o['stage']})\n",
         f"Verdict cell: test **{o['primary_test']}**, training size **{o['verdict_size']}**, small model, all seeds. "
         f"Every other cell is in the sweep tables, so a failure can be traced to where it happens.\n"]
    h1 = o["H1"]
    L.append(f"\n## H1 coverage formula: {'PASS' if h1['pass_'] else 'FAIL'}\n")
    L.append("Pass mark: max |predicted - actual coverage| <= 0.03 for every m up to half the estimation blocks, at every level and test.\n\n")
    L.append(md_table([dict(cell=k, max_abs_err=r["max_abs_err"], plugin_err=r["max_abs_err_plugin"], pass_=r["pass_"], blocks=r["n_blocks"],
                            missing_mass=r["missing_mass_from_A"], clustering=r["diag"]["within_block_clustering"],
                            final_cov=r["actual"][-1] if r["actual"] else None) for k, r in h1["cells"].items()],
                      ["cell", "max_abs_err", "plugin_err", "pass_", "blocks", "missing_mass", "clustering", "final_cov"]))
    L.append("\nSecondary (not a pass mark): estimate on the earlier half of the blocks, predict the later half. "
             "A gap here measures drift between earlier and later data.\n\n"
             + md_table([dict(cell=k, **v) for k, v in o.get("H1_ordered_split", {}).items()],
                        ["cell", "max_abs_err", "max_abs_err_plugin", "missing_mass", "pass_"]))
    w = h1["cells"][h1["worst"]]
    L.append(f"\nWorst cell `{h1['worst']}`, diagnosis:\n\n" + checks_md(w["checks"]))
    L.append("\nPredicted vs actual coverage in the worst cell:\n\n" + md_table(
        [dict(m=m, actual=a, pred_game=p, pred_plugin=pp, pred_move=q, err=e) for m, a, p, pp, q, e in
         zip(w["sizes"], w["actual"], w["pred_game"], w["pred_plugin"], w["pred_move"], w["err_game"])],
        ["m", "actual", "pred_game", "pred_plugin", "pred_move", "err"]))
    h2 = o["H2"]
    L.append(f"\n## H2 witness counts predict errors after controls: {'PASS' if h2['pass_'] else 'FAIL'}\n")
    L.append(f"Pass mark: likelihood-ratio p < 0.01 with a negative total witness effect in >= {h2['need']} of {h2['seeds']} seeds. "
             f"Seeds passing: **{h2['seeds_passing']}**.\n\n")
    L.append(md_table([dict(seed=i, p=f.get("p_all"), p_no_controls=f.get("p_no_controls"), p_binary_label=f.get("p_binary_label"),
                            G1=f.get("coefs", {}).get("G1"), G2=f.get("coefs", {}).get("G2"), G3=f.get("coefs", {}).get("G3"),
                            eff=f.get("effective_level"), mean_err=f.get("mean_err"), n=f.get("n"),
                            dropped=f.get("dropped_constant_levels")) for i, f in enumerate(h2["fits"])],
                      ["seed", "p", "p_no_controls", "p_binary_label", "G1", "G2", "G3", "eff", "mean_err", "n", "dropped"]))
    L.append("\nDiagnosis:\n\n" + checks_md(h2["checks"]))
    f0 = next((f for f in h2["fits"] if not f.get("skipped")), None)
    if f0:
        L.append("\nError by witness-count bin (seed 0), the shape of the closure effect:\n\n")
        rows = []
        for lev, d in f0["diag"]["curve_by_count_bin"].items():
            for b, v in d.items():
                rows.append(dict(level=lev, count_bin=b, n=v["n"], mean_err=v["mean_err"]))
        L.append(md_table(rows, ["level", "count_bin", "n", "mean_err"]))
        if f0["diag"]["strata"]:
            L.append("\nBy stratum:\n\n" + md_table([dict(stratum=k, **{kk: vv for kk, vv in v.items() if kk != "coefs"})
                                                      for k, v in f0["diag"]["strata"].items()], ["stratum", "n", "p", "mean_err"]))
    L.append("\nFull sweep (every model, size, seed and test)"
             + ("" if o["binary"] else "; here mean_err is the mean of log(normalised error + 0.01)") + ":\n\n" + md_table(
        h2["sweep"], ["mk", "size", "seed", "test", "n", "mean_err", "p_all", "coef_sum", "G1", "G2", "G3", "eff", "share_outside", "dropped", "skipped"]))
    h2c = o["H2c"]
    L.append(f"\n## H2c effective granularity: **{h2c['effective_level']}** (per seed {h2c['per_seed']})"
             + ("" if h2c["pass_"] is None else f" - {'PASS' if h2c['pass_'] else 'FAIL'} (chess needs G1 or G2)") + "\n\n")
    L.append(md_table([dict(seed=i, **(a or {}), controls_only=c0) for i, (a, c0) in enumerate(zip(h2c["aic"], h2c["aic_controls_only"]))],
                      ["seed", "G1", "G2", "G3", "controls_only"]) + "\n(AIC of single-level fits; lower is better.)\n")
    L.append("\n## H3 cells (coverage at the effective level vs error)\n\n")
    L.append(f"Within this system: Spearman {_fmt(o['H3_system'].get('rho'))} CI {_fmt(o['H3_system'].get('ci95'))}; "
             "the pre-registered test pools all systems of the domain (scoreboard).\n\n")
    L.append(md_table(o["H3_cells"], ["mk", "size", "test", "mean_err", "err_sd", "coverage_eff"]))
    h9 = o["H9"]
    L.append(f"\n## H9 error detection: {'PASS' if h9['pass_'] else 'FAIL'}\n\n")
    L.append(md_table([dict(score=k, auroc=v, ci95=h9["ci95"].get(k)) for k, v in h9["auroc"].items()], ["score", "auroc", "ci95"]))
    if "combined_auroc" in h9:
        L.append(f"\nConfidence + witness (fit on half, scored on the other half): AUROC {_fmt(h9['combined_auroc'])}; "
                 f"confidence alone on the same half: {_fmt(h9.get('conf_auroc_same_half'))}; "
                 f"coefficients {h9.get('combined_coefs')}\n")
    L.append("\nDiagnosis:\n\n" + checks_md(h9["checks"]))
    return "".join(L)


# ------------------------------------------------------------------------------------------------- H2b deletion
def u_deletion_analysis(ctx, u):
    c = ctx.cfg
    dom, s = u.dom, u.sys
    DS = get_ds(ctx, dom, s)
    vs = c[dom]["verdict_size"]
    test = DEL_TEST[dom]
    T = DS.tests[test]
    idx = np.sort(subset_idx(DOMAINS[dom], DS, vs))
    eps = 0.01 if DS.binary else 0.0
    pass_mark = c["deletion"]["pass_ratio"][dom]
    arms = {}
    for level in c["deletion"]["levels"]:
        plan = deletion_plan(ctx, DS, dom, level)
        k = LEVELS.index(level)
        tp = np.asarray(T["pat"][:, k])
        tg, cg = np.array(plan["targets"], np.int64), np.array(plan["controls"], np.int64)
        tm, cm = np.isin(tp, tg), np.isin(tp, cg)
        B, Aft = [], []
        for seed in c["deletion"]["seeds"]:
            B.append(load_eval(ctx, grid_name(dom, s, "S", vs, seed))[test]["err"].astype(float))
            Aft.append(load_eval(ctx, f"delete/{dom}/{s}/{level}/s{seed}")[test]["err"].astype(float))
        b, a = np.mean(B, 0), np.mean(Aft, 0)

        def per_pattern(mask, pats):
            pp = tp[mask]
            return np.array([b[mask][pp == p].mean() for p in pats]), np.array([a[mask][pp == p].mean() for p in pats])

        tb, ta = per_pattern(tm, tg)
        cb, ca = per_pattern(cm, cg)

        def stat(tb, ta, cb, ca):
            rt = (ta.mean() + eps) / max(tb.mean() + eps, 1e-12)
            rc = (ca.mean() + eps) / max(cb.mean() + eps, 1e-12)
            return rt / rc, rt, rc

        est, rt, rc = stat(tb, ta, cb, ca)
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(c["deletion"]["n_boot"]):
            i = rng.integers(0, len(tb), len(tb))
            j = rng.integers(0, len(cb), len(cb))
            bs.append(stat(tb[i], ta[i], cb[j], ca[j])[0])
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        other = ~(tm | cm)
        # witnesses that remain at coarser levels for target items after deletion
        Pidx = np.asarray(DS.pool["pat"][idx])
        keep = ~np.isin(Pidx[:, k], tg)
        coarse = {}
        for kk in range(k + 1, 3):
            cnt = witness_counts(Pidx[keep, kk], np.asarray(T["pat"][tm, kk]))
            coarse[LEVELS[kk]] = float(np.median(cnt)) if len(cnt) else 0.0
        arm = dict(level=level, plan=plan, binary=DS.binary, est=float(est), ci95=ci, target_ratio=float(rt), control_ratio=float(rc),
                   before_target=float(tb.mean()), after_target=float(ta.mean()), before_control=float(cb.mean()),
                   after_control=float(ca.mean()), other_ratio=float((a[other].mean() + eps) / max(b[other].mean() + eps, 1e-12)),
                   n_target_items=int(tm.sum()), n_control_items=int(cm.sum()), coarser_witness_median=coarse,
                   per_target=[dict(pattern=int(p), train_deleted=plan["target_train"][i], test_n=plan["target_test"][i],
                                    before=float(tb[i]), after=float(ta[i])) for i, p in enumerate(tg)],
                   pass_=bool(est >= pass_mark and ci[0] > 1.0))
        arm["checks"] = diagnose_h2b(arm, pass_mark)
        arms[level] = arm
    main = arms.get("G1") or next(iter(arms.values()))
    out = dict(domain=dom, system=s, test=test, size=vs, pass_mark=pass_mark, arms=arms, pass_=main["pass_"])
    L = [f"# {dom} / {s}: H2b deletion test - {'PASS' if out['pass_'] else 'FAIL'}\n\n",
         f"Delete every training item of 20 target patterns, retrain (seeds {c['deletion']['seeds']}), compare error on the target "
         f"test items with the same seeds trained on the full data. Statistic: (after/before on targets) / (after/before on matched "
         f"control patterns that were not deleted). Pass mark (G1 arm): >= {pass_mark} with the 95% CI above 1.\n"]
    for level, arm in arms.items():
        L.append(f"\n## {level} arm: ratio {_fmt(arm['est'])} CI {_fmt(arm['ci95'])} - {'PASS' if arm['pass_'] else 'below the mark'}\n\n")
        L.append(md_table([dict(what=k, value=arm[k]) for k in ("before_target", "after_target", "before_control", "after_control",
                                                                  "target_ratio", "control_ratio", "other_ratio", "n_target_items",
                                                                  "n_control_items")], ["what", "value"]))
        L.append(f"\nMedian coarser-level witnesses left for target items: {arm['coarser_witness_median']}\n\nDiagnosis:\n\n"
                 + checks_md(arm["checks"]) + "\nPer target:\n\n"
                 + md_table(arm["per_target"], ["pattern", "train_deleted", "test_n", "before", "after"]))
    rel = f"reports/systems/{dom}_{s}_deletion.md"
    atomic_write_bytes(ctx.store._lpath(rel), "".join(L).encode())
    ctx.store.put(rel)
    out["report"] = rel
    return out


# ------------------------------------------------------------------------------------------------- H7 curation
def u_curation_analysis(ctx, u):
    c = ctx.cfg
    cc = c["curation"]
    dom, s = u.dom, u.sys
    DS = get_ds(ctx, dom, s)
    test = CUR_TEST[dom]
    T = DS.tests[test]
    rows = []
    for budget in cc["budgets"][dom]:
        E, info, means = {}, {}, {}
        for method in cc["methods"]:
            errs = []
            for seed in cc["seeds"]:
                n = f"curate/{dom}/{s}/{method}/b{budget}/s{seed}"
                errs.append(load_eval(ctx, n)[test]["err"].astype(float))
                info[method] = (unit_result(ctx, n) or {}).get("selection", {})
            E[method] = np.mean(errs, 0)
            means[method] = [float(e.mean()) for e in errs]
        g, r = E["greedy"], E["random"]
        cl = np.asarray(T["block"])
        ucl, inv = np.unique(cl, return_inverse=True)
        mem = [np.where(inv == j)[0] for j in range(len(ucl))]
        rng = np.random.default_rng(0)

        def eff(gg, rr):
            return (rr.mean() - gg.mean()) * 100 if dom == "chess" else 1 - gg.mean() / max(rr.mean(), 1e-12)

        bs = []
        for _ in range(cc["n_boot"]):
            ii = np.concatenate([mem[j] for j in rng.integers(0, len(ucl), len(ucl))])
            bs.append(eff(g[ii], r[ii]))
        est = float(eff(g, r))
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        mark = cc["pass_mark"][dom]
        sd = float(np.mean([np.std(means[m]) for m in means]))
        seed_sd = sd * 100 if dom == "chess" else sd / max(r.mean(), 1e-12)
        b = dict(budget=budget, est=est, ci95=ci, unit="accuracy points" if dom == "chess" else "relative error reduction",
                 err_greedy=float(g.mean()), err_random=float(r.mean()), seed_means=means, seed_sd=seed_sd,
                 cov_greedy=info.get("greedy", {}).get("coverage", {}), cov_random=info.get("random", {}).get("coverage", {}),
                 items_greedy=info.get("greedy", {}).get("n_items", 0), items_random=info.get("random", {}).get("n_items", 0),
                 blocks_greedy=info.get("greedy", {}).get("n_blocks", 0), blocks_random=info.get("random", {}).get("n_blocks", 0),
                 pass_=bool(est >= mark and ci[0] > 0))
        b["checks"] = diagnose_h7(b) if b["cov_greedy"] and b["cov_random"] else []
        rows.append(b)
    smallest = sorted(rows, key=lambda x: x["budget"])[:2]
    out = dict(domain=dom, system=s, test=test, budgets=rows, pass_=all(x["pass_"] for x in smallest),
               pass_mark=cc["pass_mark"][dom])
    L = [f"# {dom} / {s}: H7 curation - {'PASS' if out['pass_'] else 'FAIL'}\n\n",
         f"Greedy coverage curation vs random blocks with the same number of training items, scored on {test}. "
         f"Pass mark: effect >= {cc['pass_mark'][dom]} ({rows[0]['unit']}) with the CI above 0, at the two smallest budgets.\n\n",
         md_table(rows, ["budget", "est", "ci95", "err_greedy", "err_random", "items_greedy", "items_random", "blocks_greedy",
                         "blocks_random", "seed_sd", "pass_"])]
    for b in rows:
        L.append(f"\n### Budget {b['budget']}\n\nCoverage of the target distribution: greedy {_short(b['cov_greedy'])}; "
                 f"random {_short(b['cov_random'])}\n\n" + (checks_md(b["checks"]) if b["checks"] else ""))
    rel = f"reports/systems/{dom}_{s}_curation.md"
    atomic_write_bytes(ctx.store._lpath(rel), "".join(L).encode())
    ctx.store.put(rel)
    out["report"] = rel
    return out


# ======================================================================================================
# SCOREBOARD: every hypothesis x system, the domain-level verdicts, unit status, failures with their diagnosis,
# and the time projection measured by the smoke stage. Rebuilt from the bucket, so any machine shows all results.
# ======================================================================================================
def _mark(v):
    return "PASS" if v is True else ("FAIL" if v is False else ("-" if v is None else str(v)))


def build_scoreboard(ctx):
    c = ctx.cfg
    st = ctx.store
    files = [f for f in st.list("results/") if f.endswith(".json")]
    st.get_many([f for f in files if not f.endswith(".error.json")])        # finished results never change
    st.get_many([f for f in files if f.endswith(".error.json")], force=True)  # error records can be updated
    units = plan_units(c)
    listed = set(files)
    for u in units:  # an error record deleted in the bucket (unit later succeeded) must not linger locally
        p = st._lpath(f"results/{u.name}.error.json")
        if os.path.exists(p) and f"results/{u.name}.error.json" not in listed:
            os.remove(p)
    rec = {u.name: jload(st._lpath(f"results/{u.name}.json")) for u in units}
    err = {u.name: jload(st._lpath(f"results/{u.name}.error.json")) for u in units}
    done = {n for n, r in rec.items() if r}
    systems = systems_in_order(c)

    def res(name):
        r = rec.get(name)
        return r.get("result") if r else None

    def state(name):
        if rec.get(name):
            return "done"
        e = err.get(name)
        if e:
            return ("failed (retried in the next session)" if not e.get("permanent") else "failed (gate)") \
                if (e.get("permanent") or e.get("attempt", 1) >= c["max_attempts"]) else "error, will retry"
        return "pending"

    rows, per_dom = [], {}
    for dom, s in systems:
        an = res(f"analysis/{dom}/{s}/SM") or res(f"analysis/{dom}/{s}/S")
        de = res(f"deletion_analysis/{dom}/{s}")
        cu = res(f"curation_analysis/{dom}/{s}")
        sm = res(f"smoke/{dom}/{s}")
        row = dict(system=f"{dom}/{s}", smoke=_mark(sm["all_ok"]) if sm else state(f"smoke/{dom}/{s}"),
                   H1=_mark(an["H1"]["pass_"]) if an else state(f"analysis/{dom}/{s}/S"),
                   H2=_mark(an["H2"]["pass_"]) if an else "",
                   H2_seeds=f"{an['H2']['seeds_passing']}/{an['H2']['seeds']}" if an else "",
                   H2c=(an["H2c"]["effective_level"] or "-") + ("" if an["H2c"]["pass_"] is None else f" ({_mark(an['H2c']['pass_'])})") if an else "",
                   H9=_mark(an["H9"]["pass_"]) if an else "",
                   H2b=(_mark(de["pass_"]) + f" ({_fmt(de['arms'].get('G1', {}).get('est'))})") if de else state(f"deletion_analysis/{dom}/{s}"),
                   H7=_mark(cu["pass_"]) if cu else state(f"curation_analysis/{dom}/{s}"))
        rows.append(row)
        d = per_dom.setdefault(dom, dict(systems=0, H1=[], H2=[], H2c=[], H9=[], H2b=[], H7=[], cells=[]))
        d["systems"] += 1
        if an:
            d["H1"].append(an["H1"]["pass_"])
            d["H2"].append(an["H2"]["pass_"])
            d["H9"].append(an["H9"]["pass_"])
            if an["H2c"]["pass_"] is not None:
                d["H2c"].append(an["H2c"]["pass_"])
            d["cells"] += an["H3_cells"]
        if de:
            d["H2b"].append(de["pass_"])
        if cu:
            d["H7"].append(cu["pass_"])
    # domain-level verdicts (pre-registered: chess >= 7 of 9 systems; each science domain judged on its one system,
    # and the science side passes with >= 2 of 3 domains)
    dom_rows, h3 = [], {}
    for dom, d in per_dom.items():
        cells = d["cells"]
        h = None
        if cells:
            x = np.array([q["coverage_eff"] for q in cells])
            y = -np.array([q["mean_err"] for q in cells])
            h = spearman_boot(x, y)
            sz = np.array([str(q["system"]) + str(q["size"]) + q["mk"] for q in cells])
            xr, yr = x.copy(), y.copy()
            for g in np.unique(sz):
                m = sz == g
                xr[m] -= x[m].mean()
                yr[m] -= y[m].mean()
            h["rho_within_size"] = spearman_boot(xr, yr)["rho"] if len(cells) >= 6 else None
            h["coverage_range"] = float(x.max() - x.min())
            h["pass_"] = bool(h["rho"] is not None and np.isfinite(h["rho"]) and h["rho"] >= c["analysis"]["h3_rho"])
            h["checks"] = diagnose_h3(h)
        h3[dom] = h
        need = c["analysis"]["chess_systems_needed"] if dom == "chess" else 1

        def agg(v):
            if not v:
                return "pending"
            return f"{sum(v)}/{len(v)} " + ("PASS" if sum(v) >= min(need, d["systems"]) else ("FAIL" if len(v) == d["systems"] else "so far"))

        dom_rows.append(dict(domain=dom, systems=d["systems"], H1=agg(d["H1"]), H2=agg(d["H2"]), H2c=agg(d["H2c"]) if dom == "chess" else "-",
                             H3=(f"rho {_fmt(h['rho'])} {_mark(h['pass_'])}" if h else "pending"), H9=agg(d["H9"]),
                             H2b=agg(d["H2b"]), H7=agg(d["H7"])))
    # unit status and failures
    kinds = {}
    for u in units:
        k = kinds.setdefault(u.kind, dict(kind=u.kind, total=0, done=0, failed=0, retry=0, pending=0, hours_done=0.0))
        k["total"] += 1
        stt = state(u.name)
        k["done" if stt == "done" else ("failed" if stt.startswith("failed") else ("retry" if stt.startswith("error") else "pending"))] += 1
        if rec.get(u.name):
            k["hours_done"] += rec[u.name].get("seconds", 0) / 3600
    fails = []
    for n, e in err.items():
        if e and not rec.get(n):
            fails.append(dict(unit=n, attempt=e.get("attempt"), permanent=e.get("permanent"), error=(e.get("error") or "")[:160],
                              likely=" / ".join(h["meaning"] for h in e.get("diagnosis", {}).get("likely", [])),
                              next=" / ".join(h["next_step"] for h in e.get("diagnosis", {}).get("likely", []))))
    # time projection from the smoke units
    proj_rows, tot = [], 0.0
    for dom, s in systems:
        sm = res(f"smoke/{dom}/{s}")
        if not sm:
            continue
        p = sm["projection"]
        tot += p["hours_training_total"] + p["hours_data_build"]
        proj_rows.append(dict(system=f"{dom}/{s}", data_build_h=p["hours_data_build"], **{k: v for k, v in p["hours_by_mode"].items()},
                              total_train_h=p["hours_training_total"],
                              steps_per_s=", ".join(f"{k} {v:.1f}" for k, v in sm["steps_per_s"].items()),
                              vram_gb=", ".join(f"{k} {v:.1f}" for k, v in sm["vram_gb"].items())))
    modes = sorted({k for r in proj_rows for k in r if "/" in k})
    # ---------------- write
    L = ["# Witness closure on real data: scoreboard\n\n",
         f"Updated {time.strftime('%Y-%m-%d %H:%M')} by {ctx.host}. {len(done)}/{len(units)} units done.\n\n",
         "## Domains (pre-registered verdicts)\n\n",
         md_table(dom_rows, ["domain", "systems", "H1", "H2", "H2c", "H3", "H9", "H2b", "H7"]),
         "\nChess needs the hypothesis to hold in at least "
         f"{c['analysis']['chess_systems_needed']} of 9 rule systems; each science domain has one system, and the science "
         "side passes when at least 2 of the 3 domains pass. H3 pools every cell of a domain (Spearman >= "
         f"{c['analysis']['h3_rho']}).\n\n## Systems\n\n",
         md_table(rows, ["system", "smoke", "H1", "H2", "H2_seeds", "H2c", "H9", "H2b", "H7"]),
         "\nPer-system reports with every number and the diagnosis of each failure: `reports/systems/`.\n"]
    for dom, h in h3.items():
        if h and not h["pass_"]:
            L.append(f"\n### H3 in {dom} failed: diagnosis\n\n" + checks_md(h["checks"]))
    L.append("\n## Units\n\n" + md_table(list(kinds.values()), ["kind", "total", "done", "failed", "retry", "pending", "hours_done"]))
    if fails:
        L.append("\n## Failed units (technical) and their likely cause\n\n" + md_table(fails, ["unit", "attempt", "permanent", "error", "likely", "next"]))
        L.append("\nFull tracebacks: `results/<unit>.error.json`.\n")
    L.append("\n## Time projection measured by the smoke stage (GPU hours, one machine)\n\n")
    if proj_rows:
        L.append(md_table(proj_rows, ["system", "data_build_h"] + modes + ["total_train_h", "steps_per_s", "vram_gb"]))
        L.append(f"\nTotal: **{tot:.1f} h** of work for one machine; with k machines running this notebook, about {tot:.1f}/k h "
                 "plus the analyses (CPU, minutes each).\n")
    else:
        L.append("_No smoke unit has finished yet._\n")
    md = "".join(L)
    for rel, data in (("reports/SCOREBOARD.md", md.encode()),
                      ("reports/scoreboard.json", json.dumps(_clean_nan(dict(domains=dom_rows, systems=rows, h3=h3, units=list(kinds.values()),
                                                                             failures=fails, projection=proj_rows, total_hours=tot)),
                                                             default=_json_default, indent=1).encode())):
        atomic_write_bytes(st._lpath(rel), data)
        st.put(rel)
    return md


UNIT_FUNCS.update(data=u_data, smoke=u_smoke, train=u_train, analysis=u_analysis,
                  deletion_analysis=u_deletion_analysis, curation_analysis=u_curation_analysis)


# ======================================================================================================
# CANDIDATE MECHANISMS ON REAL DATA (round 2). One unit per system, after its main analysis, using the same logs
# and the same trained models. Every test has a pre-registered pass rule and a placebo where one exists.
#   T-orbit     (candidate 3)  chess: board symmetries found from orbit collisions; orbit witnesses vs model error
#   T-closure   (candidate 1)  chess: generative closure of witnessed displacements; derivability vs model error
#   T-diversity (Law C, candidates 4 and 8) all domains: distinct agreeing sub-patterns vs raw counts
#   T-holonomy  (candidate 5)  chess: curvature of the move dynamics (non-commuting move pairs) vs model error
#   T-popper    (candidates 4 and 14) all domains: a falsification learner (no gradients) against the trained models
# ======================================================================================================
CAND_TESTS = ("orbit", "closure", "diversity", "holonomy", "popper")


def _sq_maps():
    sq = np.arange(64)
    f, r = sq % 8, sq // 8
    pr = np.random.default_rng(99).permutation(64).reshape(32, 2)   # a random pairing of squares (an involution, no symmetry)
    rnd = np.empty(64, np.int64)
    rnd[pr[:, 0]], rnd[pr[:, 1]] = pr[:, 1], pr[:, 0]
    return {"file_mirror": (r * 8 + (7 - f)), "rank_mirror": ((7 - r) * 8 + f), "transpose": (f * 8 + r), "random_squares": rnd}


SQ_MAPS = _sq_maps()
SYM_TRUE = "file_mirror"           # the symmetry the theory names in advance (exact except castling)


def chess_raw_keys(S, A):
    """G1 pattern of each item as an exact integer (not a hash), in the mover's frame, so that board maps can act on it.
    Returns (key fields dict, key int64)."""
    S = np.asarray(S)
    A = np.asarray(A).astype(np.int64)
    n = len(A)
    white = S[:, 64] == 1
    drop = A[:, 0] == 64
    fs = np.where(drop, 0, A[:, 0])
    ts = A[:, 1]
    code_from = S[np.arange(n), fs].astype(np.int64)
    code_to = S[np.arange(n), ts].astype(np.int64)
    pt = np.where(drop, A[:, 2], (code_from - 1) % 6 + 1)
    pt = np.where((~drop) & (code_from == 0), 0, pt)
    fsn = np.where(drop, 64, np.where(white, fs, fs ^ 56))
    tsn = np.where(white, ts, ts ^ 56)
    promo = np.where(drop, 0, A[:, 2])
    fx, tx = fs % 8, ts % 8
    ep = (pt == 1) & (~drop) & (fx != tx) & (code_to == 0)
    own_rook = np.where(white, code_to == 4, code_to == 10)
    cas = (pt == 6) & (~drop) & ((np.abs(fx - tx) >= 2) | own_rook)
    cap = (code_to != 0) & ~cas | ep
    F = dict(pt=pt, fs=fsn, ts=tsn, promo=promo, cap=cap.astype(np.int64), ep=ep.astype(np.int64), cas=cas.astype(np.int64))
    return F, _key_of(F)


def _key_of(F, fs=None, ts=None):
    fs = F["fs"] if fs is None else fs
    ts = F["ts"] if ts is None else ts
    return ((((((F["pt"] * 65 + fs) * 64 + ts) * 8 + F["promo"]) * 2 + F["cap"]) * 2 + F["ep"]) * 2 + F["cas"]).astype(np.int64)


def map_keys(F, name):
    m = SQ_MAPS[name]
    fs = np.where(F["fs"] == 64, 64, m[np.minimum(F["fs"], 63)])
    return _key_of(F, fs=fs, ts=m[F["ts"]])


_DESC_T = np.random.default_rng(2024).integers(1, 2 ** 62, (64, 16), dtype=np.int64).astype(np.uint64)


def chess_outcome_desc(S, S2, maps=()):
    """Set-hash of the board change (square, new content) in the mover's frame, and the same change mapped by each board
    map. Two items have the same local outcome iff their hashes match (up to 2^-62 collisions)."""
    S = np.asarray(S)
    S2 = np.asarray(S2)
    white = S[:, 64] == 1
    out = {k: np.zeros(len(S), np.uint64) for k in ("id",) + tuple(maps)}
    diff = S[:, :64] != S2[:, :64]
    rows, cols = np.nonzero(diff)
    code = S2[rows, cols].astype(np.int64)
    w = white[rows]
    sqn = np.where(w, cols, cols ^ 56)
    coden = np.where(w | (code == 0), code, np.where(code <= 6, code + 6, code - 6))
    for k in out:
        sq = sqn if k == "id" else SQ_MAPS[k][sqn]
        np.add.at(out[k], rows, _DESC_T[sq, coden])
    return out


def _pool_slices(DS, idx, chunk=2_000_000):
    idx = np.sort(np.asarray(idx))
    for i in range(0, len(idx), chunk):
        yield idx[i:i + chunk]


def chess_pool_keys(DS, idx, maps=()):
    """Raw keys, mapped keys, outcome hashes and block ranks of pool items idx (chunked; RAM ~ 60 bytes per item)."""
    parts = []
    for j in _pool_slices(DS, idx):
        S = np.asarray(DS.pool["S"][j])
        F, key = chess_raw_keys(S, DS.pool["A"][j])
        d = dict(key=key, pt=F["pt"], rank=np.asarray(DS.pool["rank"][j]))
        for m in maps:
            d["key_" + m] = map_keys(F, m)
        desc = chess_outcome_desc(S, DS.pool["S2"][j], maps)
        d["desc"] = desc["id"]
        for m in maps:
            d["desc_" + m] = desc[m]
        parts.append(d)
        del S
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _count_lookup(train_keys, query_keys):
    u, c = np.unique(train_keys, return_counts=True)
    i = np.searchsorted(u, query_keys)
    i[i >= len(u)] = 0
    return np.where(u[i] == query_keys, c[i], 0)


def _pair_in(a1, a2, b1, b2):
    """For each pair (a1[i], a2[i]): is it among the pairs (b1, b2)?"""
    bk = np.unique(np.stack([b1.astype(np.uint64), b2.astype(np.uint64)], 1), axis=0)
    ak = np.stack([a1.astype(np.uint64), a2.astype(np.uint64)], 1)
    v = bk.view([("a", np.uint64), ("b", np.uint64)]).ravel()
    q = np.ascontiguousarray(ak).view([("a", np.uint64), ("b", np.uint64)]).ravel()
    i = np.searchsorted(v, q)
    i[i >= len(v)] = 0
    return v[i] == q


# ------------------------------------------------------------------------------------------- the shared regression
def added_value(y, base, new, clusters, binary, n_boot=60, seed=0, max_n=300_000, sign=-1):
    """Does `new` (n, k) explain errors beyond `base` (n, b)? Likelihood-ratio test, coefficients of the new terms with a
    cluster-bootstrap CI of their sum, and the out-of-sample gain (fit on half of the clusters, score on the other).
    sign = the predicted sign of the summed coefficient (-1: more of `new` -> fewer errors)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    n0 = len(y)
    if n0 < 50:
        return dict(n=int(n0), mean_err=float(y.mean()) if n0 else None, k_new=0, p=None, coef_sum=None, pass_=False,
                    skipped="too few items")
    idx = np.arange(n0) if n0 <= max_n else np.sort(rng.choice(n0, max_n, replace=False))
    y = y[idx]
    B = np.asarray(base, float)[idx] if base is not None and np.size(base) else np.zeros((len(y), 0))
    Nw = np.asarray(new, float).reshape(n0, -1)[idx]
    cl = np.asarray(clusters)[idx]
    B = B[:, B.std(0) > 0] if B.shape[1] else B
    keep = Nw.std(0) > 0
    res = dict(n=int(len(y)), mean_err=float(y.mean()) if len(y) else None, k_new=int(keep.sum()))
    if len(y) < 50 or not keep.any() or (binary and (y.min() == y.max())):
        res.update(skipped="too few items, a constant outcome, or a constant new term", p=None, coef_sum=None, pass_=False)
        return res
    Nw = Nw[:, keep]
    X0 = _independent(np.hstack([np.ones((len(y), 1)), _std(B) if B.shape[1] else B]))
    X1 = _independent(np.hstack([X0, _std(Nw)]))
    if X1.shape[1] == X0.shape[1]:
        res.update(skipped="the new term is a linear function of the base covariates", p=None, coef_sum=None, pass_=False)
        return res
    b0, ll0, _ = _fitr(X0, y, binary)
    b1, ll1, cov1 = _fitr(X1, y, binary)
    k = Nw.shape[1]
    p = float(_st.chi2.sf(max(2 * (ll1 - ll0), 0), k))
    coefs = b1[-k:]
    ucl, inv = np.unique(cl, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(ucl))]
    boots = []
    for _ in range(n_boot):
        ii = np.concatenate([members[g] for g in rng.integers(0, len(ucl), len(ucl))])
        try:
            boots.append(float(_fitr(X1[ii], y[ii], binary)[0][-k:].sum()))
        except Exception:  # noqa: BLE001
            pass
    ci = [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))] if boots else [None, None]
    # out of sample: clusters split in half
    half = np.isin(inv, rng.permutation(len(ucl))[: len(ucl) // 2])
    oos = None
    if half.sum() > 20 and (~half).sum() > 20 and (not binary or (0 < y[half].mean() < 1 and 0 < y[~half].mean() < 1)):
        f0 = _fitr(X0[half], y[half], binary)[0]
        f1 = _fitr(X1[half], y[half], binary)[0]
        if binary:
            oos = dict(auroc_base=auroc(X0[~half] @ f0, y[~half]), auroc_full=auroc(X1[~half] @ f1, y[~half]))
        else:
            r0 = y[~half] - X0[~half] @ f0
            r1 = y[~half] - X1[~half] @ f1
            v = float(np.var(y[~half])) or 1e-12
            oos = dict(r2_base=1 - float(np.mean(r0 ** 2)) / v, r2_full=1 - float(np.mean(r1 ** 2)) / v)
    s = float(coefs.sum())
    ok_sign = (s * sign) > 0
    ci_ok = ci[0] is not None and ((ci[1] < 0) if sign < 0 else (ci[0] > 0))
    res.update(p=p, coefs=list(map(float, coefs)), coef_sum=s, ci95_sum=ci, oos=oos, n_clusters=int(len(ucl)),
               pass_=bool(p < 0.01 and ok_sign and ci_ok), predicted_sign=sign)
    return res


def _fitr(X, y, binary, l2=0.1):
    """Logistic fit by L-BFGS with a light ridge on the slopes (not the intercept): rare controls would otherwise
    separate the data and send coefficients to infinity, and plain Newton steps can overshoot when errors are rare.
    Returns (coefficients, unpenalised log-likelihood, None)."""
    if not binary:
        return _ols_fit(X, y)
    from scipy.optimize import minimize
    pen = np.r_[0.0, np.full(X.shape[1] - 1, l2)]

    def f(b):
        eta = X @ b
        ll = float(np.sum(y * eta - np.logaddexp(0, eta)))
        g = X.T @ (y - 1 / (1 + np.exp(-np.clip(eta, -30, 30))))
        return -ll + 0.5 * float(np.sum(pen * b * b)), -g + pen * b

    b0 = np.zeros(X.shape[1])
    ybar = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    b0[0] = np.log(ybar / (1 - ybar))
    r = minimize(f, b0, jac=True, method="L-BFGS-B", options=dict(maxiter=500, gtol=1e-8))
    eta = X @ r.x
    return r.x, float(np.sum(y * eta - np.logaddexp(0, eta))), None


def _independent(X, tol=1e-8):
    """Drops columns that are (numerically) linear combinations of earlier ones, keeping the order. Full sets of one-hot
    controls next to an intercept, or a coarse count that is a function of a finer one, would otherwise make the fit
    singular."""
    keep, Q = [], np.zeros((X.shape[0], 0))
    for j in range(X.shape[1]):
        v = X[:, j] - Q @ (Q.T @ X[:, j]) if Q.shape[1] else X[:, j].copy()
        nv = np.linalg.norm(v)
        if nv > tol * max(np.linalg.norm(X[:, j]), 1e-12) and nv > 1e-10:
            Q = np.hstack([Q, (v / nv)[:, None]])
            keep.append(j)
    return X[:, keep]


def _seed_verdict(fits, need=2):
    ok = [bool(f.get("pass_")) for f in fits]
    return dict(seeds_passing=int(sum(ok)), seeds=len(ok), pass_=sum(ok) >= min(need, len(ok)) if ok else None)


def _base_covariates(T, counts):
    return np.hstack([np.asarray(T["ctrlm"], float), np.log1p(np.asarray(counts, float))])


# ------------------------------------------------------------------------------------------- T-diversity (all domains)
def diversity_features(train_pat, test_pat):
    """d2 = number of distinct G1 patterns in training that share the test item's G2 pattern; d3 the same one level up."""
    out = []
    for fine, coarse in ((0, 1), (1, 2)):
        pairs = np.unique(np.stack([train_pat[:, coarse], train_pat[:, fine]], 1), axis=0)
        u, c = np.unique(pairs[:, 0], return_counts=True)
        i = np.searchsorted(u, test_pat[:, coarse])
        i[i >= len(u)] = 0
        out.append(np.where(u[i] == test_pat[:, coarse], c[i], 0))
    return np.stack(out, 1)


def t_diversity(ctx, DS, EV, sizes, vsize):
    c = ctx.cfg
    D = DOMAINS[DS.domain]
    t = DS.primary_ood
    T = DS.tests[t]
    tp = np.asarray(T["pat"])
    sweep, verdict = [], []
    for size in sizes:
        tr = np.asarray(DS.pool["pat"])[np.sort(subset_idx(D, DS, size))]
        tabs = [np.unique(tr[:, k], return_counts=True) for k in range(3)]
        cnt = _lookup(tabs, tp)
        div = diversity_features(tr, tp)
        elig = (cnt[:, 0] == 0) & (cnt[:, 1] > 0)    # the answer has to come from a coarser level
        for seed in c["seeds"]["S"]:
            y = _y(EV[("S", size, seed)][t], DS.binary)
            f = added_value(y[elig], _base_covariates(T, cnt)[elig], np.log1p(div[elig]), np.asarray(T["block"])[elig],
                            DS.binary, n_boot=c["candidates"]["n_boot"] if size == vsize else 10, seed=seed)
            # the reverse question: do raw counts add anything once diversity is known? (Law C says: little)
            g = added_value(y[elig], np.hstack([np.asarray(T["ctrlm"], float), np.log1p(div)])[elig],
                            np.log1p(cnt[:, 1:])[elig], np.asarray(T["block"])[elig], DS.binary, n_boot=0, seed=seed)
            row = dict(size=size, seed=seed, eligible=int(elig.sum()), p=f.get("p"), coef_sum=f.get("coef_sum"),
                       ci95=f.get("ci95_sum"), pass_=f.get("pass_"), oos=f.get("oos"), counts_given_diversity_p=g.get("p"),
                       counts_given_diversity_coef=g.get("coef_sum"), skipped=f.get("skipped"))
            sweep.append(row)
            if size == vsize:
                verdict.append(f)
    v = _seed_verdict(verdict)
    v.update(test=t, size=vsize, eligible=int(sweep[[r["size"] for r in sweep].index(vsize)]["eligible"]) if sweep else 0,
             testable=bool(verdict) and all(not f.get("skipped") for f in verdict) and
             verdict[0]["n"] >= c["candidates"]["min_items"])
    if not v["testable"]:
        v["pass_"] = None
    v["sweep"] = sweep
    v["fits"] = verdict
    return v


# ------------------------------------------------------------------------------------------- T-orbit (chess)
def t_orbit(ctx, DS, EV, sizes, vsize):
    """Data-only part: collisions under each board map, predicted from half of the games (unbiased rarefaction on the
    union of the two patterns) and counted on the other half; per piece type, the share of seen patterns whose image is
    also seen, and outcome agreement on every collision. Model part: test items never seen exactly (G1 count 0); does
    the count of their mirror image in training lower the error? A placebo map (a fixed random pairing of patterns of
    the same piece type) must show nothing."""
    c = ctx.cfg["candidates"]
    D = DOMAINS["chess"]
    maps = tuple(SQ_MAPS)
    big = max(sizes)
    idx_all = subset_idx(D, DS, big)
    P = chess_pool_keys(DS, idx_all, maps)
    rank = P["rank"]
    nb = int(rank.max()) + 1
    out = dict(blocks=nb, items=int(len(rank)), maps={})
    # ---- collision law, half A predicts half B
    rng = np.random.default_rng(0)
    perm = rng.permutation(nb)
    inA = np.zeros(nb, bool)
    inA[perm[: nb // 2]] = True
    A_items = inA[rank]
    nA, nB = int(inA.sum()), int(nb - inA.sum())
    grid = sorted({int(x) for x in np.unique(np.geomspace(1, max(nB, 1), 14).astype(int))})
    test_keys = chess_raw_keys(DS.tests["test_rand"]["S"], DS.tests["test_rand"]["A"])[1]
    for m in maps:
        x, gx = P["key"], P["key_" + m]
        # unordered pairs {x, gx}, x != gx, over every key ever seen in the pool
        ux = np.unique(x)
        uimg = np.unique(gx)
        allk = np.union1d(ux, uimg)
        # mapped key for every key in allk (keys are exact, so the map is computed by decoding fields)
        img = _map_keyspace(allk, m)
        pair_lo = np.minimum(allk, img)
        pair_hi = np.maximum(allk, img)
        nontriv = pair_lo != pair_hi
        pairs = np.unique(np.stack([pair_lo[nontriv], pair_hi[nontriv]], 1), axis=0)
        # blocks per key in half A, and blocks containing either member of a pair in half A
        kb = np.unique(np.stack([x[A_items], rank[A_items]], 1), axis=0)
        k_lo = _count_lookup(kb[:, 0], pairs[:, 0])
        k_hi = _count_lookup(kb[:, 0], pairs[:, 1])
        both = _pair_blocks(kb, pairs)
        k_union = k_lo + k_hi - both
        rowsB = []
        # observed in half B: random subsets of m blocks, several draws
        Bblocks = np.flatnonzero(~inA)
        xB, rB = x[~A_items], rank[~A_items]
        for mm in grid:
            pred = float(np.sum(1 - noncoverage_unbiased(k_lo, nA, mm) - noncoverage_unbiased(k_hi, nA, mm)
                                + noncoverage_unbiased(k_union, nA, mm))) if mm <= nA else None
            obs = []
            for d in range(c["collision_draws"]):
                pick = np.zeros(nb, bool)
                pick[rng.choice(Bblocks, mm, replace=False)] = True
                seen = np.unique(xB[pick[rB]])
                obs.append(int((np.isin(pairs[:, 0], seen) & np.isin(pairs[:, 1], seen)).sum()))
            rowsB.append(dict(blocks=mm, predicted=pred, observed=float(np.mean(obs)), observed_sd=float(np.std(obs))))
        # pre-registered: judged where at least 20 collisions are predicted (below that, a handful of draws is pure noise)
        ok = [abs(r["observed"] - r["predicted"]) / r["predicted"] for r in rowsB
              if r["predicted"] is not None and r["predicted"] >= 20]
        law = dict(rows=rowsB, max_rel_err=float(max(ok)) if ok else None,
                   pass_=bool(ok) and max(ok) <= c["collision_tol"])
        # ---- per piece type: support closure and outcome agreement over the whole pool
        first = {}
        per_piece = {}
        seen_keys = ux
        img_seen = np.isin(_map_keyspace(seen_keys, m), seen_keys)
        pt_of = _pt_of_key(seen_keys)
        for p_ in np.unique(pt_of):
            mk = pt_of == p_
            per_piece[int(p_)] = dict(patterns=int(mk.sum()), image_seen=float(img_seen[mk].mean()))
        # outcome agreement: a collision pair agrees if some outcome of x, mapped, equals some outcome of g(x)
        coll = np.isin(x, seen_keys[img_seen])
        agree_item = _pair_in(gx[coll], P["desc_" + m][coll], x, P["desc"])
        kk = x[coll]
        uk, inv = np.unique(kk, return_inverse=True)
        agree_key = np.zeros(len(uk), bool)
        np.logical_or.at(agree_key, inv, agree_item)
        pt_k = _pt_of_key(uk)
        for p_ in per_piece:
            mk = pt_k == p_
            per_piece[p_]["collisions"] = int(mk.sum())
            per_piece[p_]["agreement"] = float(agree_key[mk].mean()) if mk.any() else None
        # ---- detection time vs coverage time (blocks in pool order)
        fr = _first_rank(x, rank)
        det, cov50 = None, None
        tk_first = _lookup_first(fr, test_keys)
        for mm in sorted(set(grid + [nb])):
            s_ = fr[0][fr[1] < mm]
            ins = np.isin(s_, _map_keyspace(s_, m))
            n_coll = int(ins.sum()) // 2
            if det is None and n_coll >= c["detect_collisions"]:
                det = mm
            if cov50 is None and np.mean(tk_first < mm) >= 0.5:
                cov50 = mm
        out["maps"][m] = dict(collision_law=law, per_piece=per_piece, overall_image_seen=float(img_seen.mean()),
                              overall_agreement=float(agree_key.mean()) if len(agree_key) else None,
                              blocks_to_detect=det, blocks_to_cover_half_test=cov50)
    # ---- model part: orbit witnesses of unseen test items, against a placebo pairing
    t = "test_rand"
    T = DS.tests[t]
    F, tk = chess_raw_keys(T["S"], T["A"])
    sweep, verdict, placebo_v = [], [], []
    for size in sizes:
        idx = subset_idx(D, DS, size)
        trk = P["key"][rank < _blocks_in(DS, idx)] if size != big else P["key"]
        tabs = _count_tables(DS, idx)
        cnt = _lookup(tabs, np.asarray(T["pat"]))
        g1 = _count_lookup(trk, tk)
        w_true = _count_lookup(trk, map_keys(F, SYM_TRUE))
        w_plac = _count_lookup(trk, _placebo_keys(tk, trk))
        elig = g1 == 0
        for seed in ctx.cfg["seeds"]["S"]:
            y = _y(EV[("S", size, seed)][t], DS.binary)
            base = _base_covariates(T, cnt)[elig]
            nbt = c["n_boot"] if size == vsize else 10
            f = added_value(y[elig], base, np.log1p(w_true[elig]), np.asarray(T["block"])[elig], True, n_boot=nbt, seed=seed)
            g = added_value(y[elig], base, np.log1p(w_plac[elig]), np.asarray(T["block"])[elig], True, n_boot=nbt, seed=seed)
            sweep.append(dict(size=size, seed=seed, eligible=int(elig.sum()), with_mirror_witness=int((w_true[elig] > 0).sum()),
                              true_p=f.get("p"), true_coef=f.get("coef_sum"), true_ci=f.get("ci95_sum"), true_pass=f.get("pass_"),
                              placebo_p=g.get("p"), placebo_coef=g.get("coef_sum"), placebo_ci=g.get("ci95_sum"),
                              placebo_pass=g.get("pass_"), err_with_mirror=float(y[elig & (w_true > 0)].mean()) if (elig & (w_true > 0)).any() else None,
                              err_without_mirror=float(y[elig & (w_true == 0)].mean()) if (elig & (w_true == 0)).any() else None))
            if size == vsize:
                verdict.append(f)
                placebo_v.append(g)
    v = _seed_verdict(verdict)
    pv = _seed_verdict(placebo_v)
    v["placebo_seeds_passing"] = pv["seeds_passing"]
    v["testable"] = bool(verdict) and all(not f.get("skipped") for f in verdict) and verdict[0]["n"] >= c["min_items"]
    v["pass_"] = (bool(v["pass_"]) and not pv["pass_"]) if v["testable"] else None
    law_ok = out["maps"][SYM_TRUE]["collision_law"]["pass_"]
    det = out["maps"][SYM_TRUE]
    out.update(model=dict(v, sweep=sweep, fits=verdict, placebo_fits=placebo_v), collision_law_pass=law_ok,
               detect_before_cover=(det["blocks_to_detect"] is not None and (det["blocks_to_cover_half_test"] is None or
                                                                             det["blocks_to_detect"] < det["blocks_to_cover_half_test"])))
    out["pass_"] = v["pass_"]
    return out


def _blocks_in(DS, idx):
    return int(np.asarray(DS.pool["rank"])[np.asarray(idx)].max()) + 1 if len(idx) else 0


def _decode(keys):
    k = np.asarray(keys, np.int64)
    cas = k % 2; k = k // 2
    ep = k % 2; k = k // 2
    cap = k % 2; k = k // 2
    promo = k % 8; k = k // 8
    ts = k % 64; k = k // 64
    fs = k % 65; pt = k // 65
    return dict(pt=pt, fs=fs, ts=ts, promo=promo, cap=cap, ep=ep, cas=cas)


def _map_keyspace(keys, name):
    return map_keys(_decode(keys), name)


def _pt_of_key(keys):
    return _decode(keys)["pt"]


def _pair_blocks(kb, pairs):
    """Number of half-A blocks that contain BOTH members of each pair (vectorised join on (pair, block))."""
    if len(pairs) == 0 or len(kb) == 0:
        return np.zeros(len(pairs), np.int64)
    pid = np.arange(len(pairs))
    o_lo, o_hi = np.argsort(pairs[:, 0]), np.argsort(pairs[:, 1])
    lo_sorted, hi_sorted = pairs[o_lo, 0], pairs[o_hi, 1]

    def members(sorted_keys, order):
        i = np.searchsorted(sorted_keys, kb[:, 0])
        i[i >= len(sorted_keys)] = 0
        hit = sorted_keys[i] == kb[:, 0]
        return pid[order[i[hit]]], kb[hit, 1]

    p_lo, b_lo = members(lo_sorted, o_lo)
    p_hi, b_hi = members(hi_sorted, o_hi)
    both = _pair_in(p_lo, b_lo, p_hi, b_hi)
    return np.bincount(p_lo[both], minlength=len(pairs)).astype(np.int64)


def _first_rank(keys, rank):
    order = np.lexsort((rank, keys))
    k, r = keys[order], rank[order]
    first = np.r_[True, k[1:] != k[:-1]]
    return k[first], r[first]


def _lookup_first(fr, q):
    u, r = fr
    i = np.searchsorted(u, q)
    i[i >= len(u)] = 0
    return np.where(u[i] == q, r[i], np.iinfo(np.int64).max)


def _placebo_keys(test_keys, train_keys):
    """A fixed random pairing among the training keys of the same piece type: same count distribution as a real orbit
    witness, no symmetry behind it. Test keys absent from training are paired with a random training key of their type."""
    rng = np.random.default_rng(31)
    u = np.unique(train_keys)
    pt = _pt_of_key(u)
    pt_t = _pt_of_key(test_keys)
    out = np.empty(len(test_keys), np.int64)
    h = (test_keys * np.int64(0x9E3779B1)) & np.int64(0x7FFFFFFF)
    for p_ in np.unique(pt_t):
        pool = u[pt == p_]
        m = pt_t == p_
        if len(pool) == 0:
            out[m] = -1
            continue
        shuf = rng.permutation(pool)
        out[m] = shuf[h[m] % len(shuf)]
    return out


# ------------------------------------------------------------------------------------------- T-closure (chess)
SLIDERS = (3, 4, 5)   # bishop, rook, queen: composing two collinear moves gives a move. Pawn, knight, king: it does not.


def _disp(F):
    fs = np.where(F["fs"] == 64, F["ts"], F["fs"])
    return F["ts"] % 8 - fs % 8, F["ts"] // 8 - fs // 8


def closure_depth(train_F, test_F, max_depth=7):
    """Generative closure of candidate 1 on exact witnesses. A test move fs -> ts of piece p along a straight line is
    derivable at depth L if the squares of that line can be crossed by L witnessed moves of the same piece, each of
    them an exact training move (from-square, to-square) in the same direction: fs -> s_a -> s_b -> ... -> ts.
    1 = the exact move (any flags) was witnessed; 0 = not derivable. Computed for every piece; composition is a valid
    rule only for sliders (bishop, rook, queen), so the other pieces act as a built-in placebo."""
    ok = (train_F["cas"] == 0) & (train_F["fs"] != 64)
    edges = set(((train_F["pt"][ok] * 64 + train_F["fs"][ok]) * 64 + train_F["ts"][ok]).tolist())
    fs_all, ts_all, pt_all = test_F["fs"], test_F["ts"], test_F["pt"]
    out = np.zeros(len(ts_all), np.int64)
    for i in range(len(ts_all)):
        fs, ts, p_ = int(fs_all[i]), int(ts_all[i]), int(pt_all[i])
        if fs == 64 or test_F["cas"][i]:
            continue
        dx, dy = ts % 8 - fs % 8, ts // 8 - fs // 8
        k = max(abs(dx), abs(dy))
        if k == 0 or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
            continue
        ux, uy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        ray = [fs + j * (uy * 8 + ux) for j in range(k + 1)]
        base = p_ * 4096
        dist = [0] + [10 ** 6] * k
        for j in range(1, k + 1):
            for i0 in range(j):
                if dist[i0] < 10 ** 6 and (base + ray[i0] * 64 + ray[j]) in edges:
                    dist[j] = min(dist[j], dist[i0] + 1)
        out[i] = dist[k] if dist[k] <= max_depth else 0
    return out


def t_closure(ctx, DS, EV, sizes, vsize):
    c = ctx.cfg["candidates"]
    D = DOMAINS["chess"]
    t = "test_rand"
    T = DS.tests[t]
    TF, tk = chess_raw_keys(T["S"], T["A"])
    sweep, by_size = [], {}
    for size in sizes:
        idx = np.sort(subset_idx(D, DS, size))
        trF_parts, trk_parts = [], []
        for j in _pool_slices(DS, idx):
            F, k = chess_raw_keys(DS.pool["S"][j], DS.pool["A"][j])
            trF_parts.append(F)
            trk_parts.append(k)
        trF = {k: np.concatenate([p[k] for p in trF_parts]) for k in trF_parts[0]}
        cnt = _lookup(_count_tables(DS, idx), np.asarray(T["pat"]))
        depth = closure_depth(trF, TF)
        # eligible: the exact move was never witnessed (depth != 1, G1 count 0), and it is a straight-line move of at
        # least two squares (only then can two witnessed moves compose into it)
        straight_len = np.maximum(np.abs(_disp(TF)[0]), np.abs(_disp(TF)[1]))
        dxy = _disp(TF)
        straight = (dxy[0] == 0) | (dxy[1] == 0) | (np.abs(dxy[0]) == np.abs(dxy[1]))
        elig_all = (depth != 1) & (cnt[:, 0] == 0) & straight & (straight_len >= 2) & (TF["cas"] == 0) & (TF["fs"] != 64)
        z = np.where(depth > 0, 1.0 / np.maximum(depth, 1), 0.0)
        for group, gm in (("sliders", np.isin(TF["pt"], SLIDERS)), ("non_sliders", ~np.isin(TF["pt"], SLIDERS))):
            elig = elig_all & gm
            for seed in ctx.cfg["seeds"]["S"]:
                y = _y(EV[("S", size, seed)][t], True)
                f = added_value(y[elig], _base_covariates(T, cnt)[elig], z[elig], np.asarray(T["block"])[elig], True,
                                n_boot=c["n_boot"] if size == min(sizes) else 10, seed=seed)
                sweep.append(dict(size=size, seed=seed, group=group, eligible=int(elig.sum()), derivable=int((depth[elig] > 0).sum()),
                                  err_derivable=float(y[elig & (depth > 0)].mean()) if (elig & (depth > 0)).any() else None,
                                  err_not=float(y[elig & (depth == 0)].mean()) if (elig & (depth == 0)).any() else None,
                                  p=f.get("p"), coef=f.get("coef_sum"), ci95=f.get("ci95_sum"), pass_=f.get("pass_"),
                                  skipped=f.get("skipped")))
                by_size.setdefault((size, group), []).append(f)
        by_size[(size, "closure_coverage")] = dict(plain=float((cnt[:, 1] > 0).mean()),
                                                   with_closure=float(((cnt[:, 1] > 0) | (depth > 0)).mean()))
    vs = min(sizes)   # pre-registered: the smallest data size, where most displacements are still unwitnessed
    fits = by_size[(vs, "sliders")]
    v = _seed_verdict(fits)
    v["testable"] = all(not f.get("skipped") for f in fits) and fits[0]["n"] >= c["min_items"]
    if not v["testable"]:
        v["pass_"] = None
    nf = by_size[(vs, "non_sliders")]
    v.update(size=vs, test=t, non_slider=_seed_verdict(nf), sweep=sweep,
             closure_coverage={str(s): by_size[(s, "closure_coverage")] for s in sizes}, fits=fits)
    return v


# ------------------------------------------------------------------------------------------- T-holonomy (chess)
def board_from_state(s, system):
    VB = chess.variant.find_variant(_PGN_VARIANT_NAME[system]) if system not in ("standard", "chess960") else chess.Board
    b = VB(chess960=(system == "chess960"))
    b.clear_board()
    for sq in range(64):
        v = int(s[sq])
        if v:
            b.set_piece_at(sq, chess.Piece((v - 1) % 6 + 1, chess.WHITE if v <= 6 else chess.BLACK))
    b.turn = chess.WHITE if s[64] == 1 else chess.BLACK
    cr = 0
    for bit, sq in ((65, chess.H1), (66, chess.A1), (67, chess.H8), (68, chess.A8)):
        if s[bit]:
            cr |= chess.BB_SQUARES[sq]
    b.castling_rights = cr
    b.castling_rights = b.clean_castling_rights()
    if s[69]:
        b.ep_square = chess.square(int(s[69]) - 1, 5 if b.turn == chess.WHITE else 2)
    if hasattr(b, "pockets"):
        for i, pt in enumerate((chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)):
            for _ in range(int(s[70 + i])):
                b.pockets[chess.WHITE].add(pt)
            for _ in range(int(s[75 + i])):
                b.pockets[chess.BLACK].add(pt)
    if hasattr(b, "remaining_checks"):
        b.remaining_checks[chess.WHITE] = int(s[80])
        b.remaining_checks[chess.BLACK] = int(s[81])
    return b


def _move_of(a):
    if a[0] == 64:
        return chess.Move(int(a[1]), int(a[1]), drop=int(a[2]))
    return chess.Move(int(a[0]), int(a[1]), promotion=int(a[2]) or None)


def _snapshot(b):
    p = getattr(b, "pockets", None)
    return b.board_fen() + ("" if p is None else str(p[0]) + "/" + str(p[1]))


def _commutes(b, a, m):
    try:
        x = b.copy(stack=False)
        x.push(a)
        if x.is_variant_end():
            return False
        x.push(chess.Move.null())
        if not x.is_legal(m):
            return False
        x.push(m)
        y = b.copy(stack=False)
        y.push(m)
        if y.is_variant_end():
            return False
        y.push(chess.Move.null())
        if not y.is_legal(a):
            return False
        y.push(a)
        return _snapshot(x) == _snapshot(y)
    except Exception:  # noqa: BLE001
        return False


def holonomy_chunk(args):
    """Worker: curvature of each item = share of other legal moves of the mover that do not commute with the logged move
    (played in either order, with a pass in between). NaN when the state cannot be rebuilt or the move is not legal."""
    S, A, system, k, seed = args
    rng = random.Random(seed)
    out = np.full(len(S), np.nan, np.float32)
    for i in range(len(S)):
        try:
            b = board_from_state(S[i], system)
            a = _move_of(A[i])
            if not b.is_legal(a):
                continue
            others = [m for m in b.legal_moves if m != a]
            if not others:
                continue
            pick = rng.sample(others, min(k, len(others)))
            out[i] = 1.0 - sum(_commutes(b, a, m) for m in pick) / len(pick)
        except Exception:  # noqa: BLE001
            continue
    return out


def holonomy_items(ctx, S, A, system):
    import multiprocessing as mp
    c = ctx.cfg["candidates"]
    S = np.asarray(S)
    A = np.asarray(A)
    chunks = [(S[i:i + 500], A[i:i + 500], system, c["holonomy_pairs"], i) for i in range(0, len(S), 500)]
    if ctx.workers > 1:
        with mp.get_context("fork").Pool(ctx.workers) as pool:
            parts = pool.map(holonomy_chunk, chunks)
    else:
        parts = [holonomy_chunk(x) for x in chunks]
    return np.concatenate(parts) if parts else np.zeros(0, np.float32)


def t_holonomy(ctx, DS, EV, sizes, vsize):
    c = ctx.cfg["candidates"]
    D = DOMAINS["chess"]
    t = "test_rand"
    T = DS.tests[t]
    t0 = time.time()
    kappa = holonomy_items(ctx, T["S"], T["A"], DS.system)
    ok = np.isfinite(kappa)
    sweep, fits = [], []
    for size in sizes:
        cnt = _lookup(_count_tables(DS, subset_idx(D, DS, size)), np.asarray(T["pat"]))
        for seed in ctx.cfg["seeds"]["S"]:
            y = _y(EV[("S", size, seed)][t], True)
            f = added_value(y[ok], _base_covariates(T, cnt)[ok], kappa[ok], np.asarray(T["block"])[ok], True,
                            n_boot=c["n_boot"] if size == vsize else 10, seed=seed, sign=+1)
            q = np.quantile(kappa[ok], [0.5]) if ok.any() else [0]
            sweep.append(dict(size=size, seed=seed, n=int(ok.sum()), p=f.get("p"), coef=f.get("coef_sum"), ci95=f.get("ci95_sum"),
                              pass_=f.get("pass_"), err_flat=float(y[ok & (kappa == 0)].mean()) if (ok & (kappa == 0)).any() else None,
                              err_curved=float(y[ok & (kappa > q[0])].mean()) if (ok & (kappa > q[0])).any() else None))
            if size == vsize:
                fits.append(f)
    v = _seed_verdict(fits)
    v["testable"] = bool(fits) and all(not f.get("skipped") for f in fits) and fits[0]["n"] >= c["min_items"]
    if not v["testable"]:
        v["pass_"] = None
    v.update(test=t, size=vsize, items=int(len(kappa)), rebuilt=int(ok.sum()), seconds=time.time() - t0,
             kappa_mean=float(np.nanmean(kappa)) if ok.any() else None,
             kappa_share_zero=float(np.mean(kappa[ok] == 0)) if ok.any() else None, sweep=sweep, fits=fits)
    return v


# ------------------------------------------------------------------------------------------- T-popper (all domains)
def popper_predict(train_pat, train_out, test_pat, levels=(0, 1, 2)):
    """The falsification learner (no gradients). For each test item: if its exact pattern (G1) was seen, return the
    outcome seen there most often. Otherwise go to the finest coarser level whose rule cell is alive: a cell (pattern at
    level G) is alive if all of its distinct finer sub-patterns agree on the outcome (one disagreeing sub-pattern kills
    it). Confidence follows Law C: the number of distinct agreeing sub-patterns. Returns (prediction, level used, d)."""
    n = len(test_pat)
    pred = np.full(n, -1, np.int64)
    lvl = np.full(n, -1, np.int64)
    dcnt = np.zeros(n, np.int64)
    # level 0: memorised outcome (mode)
    pairs, pc = np.unique(np.stack([train_pat[:, 0], train_out], 1), axis=0, return_counts=True)
    order = np.lexsort((-pc, pairs[:, 0]))
    pairs = pairs[order]
    first = np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]
    u0, o0 = pairs[first, 0], pairs[first, 1]
    i = np.searchsorted(u0, test_pat[:, 0]); i[i >= len(u0)] = 0
    hit = u0[i] == test_pat[:, 0]
    pred[hit], lvl[hit] = o0[i[hit]], 0
    for L in levels[1:]:
        # sub-pattern = the pattern one level finer; distinct (sub-pattern, outcome) pairs per cell
        fine = L - 1
        tri = np.unique(np.stack([train_pat[:, L], train_pat[:, fine], train_out], 1), axis=0)
        cell, sub, out = tri[:, 0], tri[:, 1], tri[:, 2]
        uc, start, cnt = np.unique(cell, return_index=True, return_counts=True)
        alive = np.zeros(len(uc), bool)
        rule = np.zeros(len(uc), np.int64)
        d = np.zeros(len(uc), np.int64)
        # alive iff one outcome only across all sub-patterns
        nout = np.add.reduceat(np.r_[1, (out[1:] != out[:-1]) | (cell[1:] != cell[:-1])].astype(np.int64), start)
        alive = nout == 1
        rule = out[start]
        d = np.array([len(np.unique(sub[s:s + k])) for s, k in zip(start, cnt)], np.int64)
        need = pred < 0
        j = np.searchsorted(uc, test_pat[:, L]); j[j >= len(uc)] = 0
        h = need & (uc[j] == test_pat[:, L]) & alive[j]
        pred[h], lvl[h], dcnt[h] = rule[j[h]], L, d[j[h]]
    return pred, lvl, dcnt


def chess_outcome_class(DS, d):
    """Outcome label of a chess item for the Popper learner: the board change in the mover's frame, relative to the
    move's target square (so that one rule cell can cover translated patterns)."""
    S, S2, A = np.asarray(d["S"]), np.asarray(d["S2"]), np.asarray(d["A"])
    white = S[:, 64] == 1
    ts = np.where(white, A[:, 1], A[:, 1] ^ 56).astype(np.int64)
    diff = S[:, :64] != S2[:, :64]
    rows, cols = np.nonzero(diff)
    code = S2[rows, cols].astype(np.int64)
    w = white[rows]
    sqn = np.where(w, cols, cols ^ 56)
    coden = np.where(w | (code == 0), code, np.where(code <= 6, code + 6, code - 6))
    rel = (sqn // 8 - ts[rows] // 8 + 8) * 17 + (sqn % 8 - ts[rows] % 8 + 8)
    T = np.random.default_rng(77).integers(1, 2 ** 62, (17 * 17, 16), dtype=np.int64).astype(np.uint64)
    h = np.zeros(len(S), np.uint64)
    np.add.at(h, rows, T[rel, coden])
    # extra tokens (turn, castling rights, en-passant file, pockets, checks) enter as their CHANGE, so that "this move
    # removes the castling right it touches" is one outcome whatever the rights were before
    dm = S2[:, 64:].astype(np.int64) - S[:, 64:].astype(np.int64)
    # mover's frame: for Black, the colour-specific tokens swap places and the turn change is mirrored
    perm = np.r_[0, 3, 4, 1, 2, 5, np.arange(11, 16), np.arange(6, 11), 17, 16]
    dm = np.where(white[:, None], dm, dm[:, perm])
    dm[:, 0] = np.where(white, dm[:, 0], -dm[:, 0])
    dm[:, 5] = S2[:, 69]          # the en-passant file is set by the move itself, whatever it was before: absolute
    dmeta = (dm % 16).astype(np.uint64)
    meta = (dmeta * (np.uint64(16) ** np.arange(18, dtype=np.uint64))).sum(1)
    return (h ^ (meta * np.uint64(0x9E3779B97F4A7C15))).view(np.int64)


def apply_chess_outcome(DS, d, pred_class, train_examples):
    """Turns a predicted outcome class into a predicted next state, by replaying one training example of that class
    on the test item (relative to its target square). Returns a boolean 'exactly right' per item."""
    S, S2, A = np.asarray(d["S"]), np.asarray(d["S2"]), np.asarray(d["A"])
    true_cls = chess_outcome_class(DS, d)
    # an outcome class fixes the board change relative to the target square, so the predicted state is right iff the
    # class is the true class (classes are exact set-hashes of the relative change and the new extra tokens)
    return (pred_class == true_cls) & (pred_class != -1)


def popper_outcomes(DS, d):
    if DS.domain == "chess":
        return chess_outcome_class(DS, d)
    if DS.domain == "chem":
        return np.asarray(d["tgt_hash"]) if "tgt_hash" in d else None
    return None


def t_popper(ctx, DS, EV, sizes, vsize):
    """The falsification learner against the trained transformer / LSTM, on the same training subsets and test items.
    Chess: exact next state. Science domains with continuous targets are not testable by this learner (it predicts
    classes), and are reported as such."""
    c = ctx.cfg["candidates"]
    D = DOMAINS[DS.domain]
    if DS.domain != "chess":
        return dict(pass_=None, testable=False, reason="the falsification learner predicts discrete outcomes; "
                    "this domain's target is continuous (rivers, air) or a sequence (chemistry)")
    rows, verdict = [], None
    tcls = {t: chess_outcome_class(DS, DS.tests[t]) for t in DS.tests}
    for size in sizes:   # the training outcomes are computed once per size and shared by both test sets
        idx = np.sort(subset_idx(D, DS, size))
        pcls, ppat = [], []
        for j in _pool_slices(DS, idx):
            sl = {k: DS.pool[k][j] for k in ("S", "S2", "A")}
            pcls.append(chess_outcome_class(DS, sl))
            ppat.append(np.asarray(DS.pool["pat"][j]))
        pcls, ppat = np.concatenate(pcls), np.concatenate(ppat)
        for t in DS.tests:
            T = DS.tests[t]
            pred, lvl, dd = popper_predict(ppat, pcls, np.asarray(T["pat"]))
            right = (pred == tcls[t]) & (pred != -1)
            err_p = 1 - right.astype(float)
            errs_m = [float(np.mean(EV[("S", size, s)][t]["bin"])) for s in ctx.cfg["seeds"]["S"]]
            bm = np.mean([EV[("S", size, s)][t]["bin"] for s in ctx.cfg["seeds"]["S"]], 0)
            diff = effect_with_ci(bm, err_p, np.asarray(T["block"]), np.asarray(T["block"]), n_boot=c["n_boot"], ratio=False)
            rows.append(dict(test=t, size=size, popper_err=float(err_p.mean()), model_err=float(np.mean(errs_m)),
                             model_err_sd=float(np.std(errs_m)), abstain=float((pred == -1).mean()),
                             level_share={f"G{L + 1}": float(np.mean(lvl == L)) for L in range(3)},
                             popper_err_by_level={f"G{L + 1}": float(err_p[lvl == L].mean()) for L in range(3) if (lvl == L).any()},
                             model_err_by_popper_level={f"G{L + 1}": float(bm[lvl == L].mean()) for L in range(3) if (lvl == L).any()},
                             diff_model_minus_popper=diff))
            if t == DS.primary_ood and size == min(sizes):
                verdict = rows[-1]
        del pcls, ppat
        trim_ram()
    # pre-registered: at the smallest data size, on the off-distribution test, the falsification learner's error is lower
    # than the trained model's (seed mean), with a cluster-bootstrap CI of the difference above 0
    d = verdict["diff_model_minus_popper"]
    p_ = bool(d.get("ci95") and d["ci95"][0] is not None and d["ci95"][0] > 0)
    return dict(pass_=p_, testable=True, verdict_cell=dict(test=DS.primary_ood, size=min(sizes)), rows=rows)


# ------------------------------------------------------------------------------------------- the unit and its report
def u_candidates(ctx, u):
    c = ctx.cfg
    dom, s = u.dom, u.sys
    DS = get_ds(ctx, dom, s)
    sizes = planned_sizes(c, dom, s)
    vsize = c[dom]["verdict_size"]
    EV = {("S", size, seed): load_eval(ctx, grid_name(dom, s, "S", size, seed)) for size in sizes for seed in c["seeds"]["S"]}
    out = dict(domain=dom, system=s, sizes=sizes, verdict_size=vsize, tests={})
    todo = ["diversity", "popper"] + (["orbit", "closure", "holonomy"] if dom == "chess" else [])
    for name in todo:
        t0 = time.time()
        log(f"  candidate test {name} on {dom}/{s}")
        try:
            r = globals()["t_" + name](ctx, DS, EV, sizes, vsize)
        except Exception as e:  # noqa: BLE001  one failed test must not hide the others; it is reported with its traceback
            r = dict(pass_=None, testable=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-6000:])
            log(f"    {name} FAILED: {type(e).__name__}: {e}")
        r["seconds"] = time.time() - t0
        out["tests"][name] = r
        trim_ram()
    md = candidate_report_md(out)
    rel = f"reports/candidates/{dom}_{s}.md"
    atomic_write_bytes(ctx.store._lpath(rel), md.encode())
    ctx.store.put(rel)
    out["report"] = rel
    return out


def candidate_report_md(o):
    L = [f"# Candidate mechanisms on {o['domain']} / {o['system']}\n\n",
         md_table([dict(test=k, testable="yes" if v.get("testable", v.get("pass_") is not None) else "no", verdict=_mark(v.get("pass_")),
                        seeds=f"{v.get('seeds_passing', '-')}/{v.get('seeds', '-')}", note=(v.get("error") or v.get("reason") or "")[:120],
                        seconds=round(v.get("seconds", 0), 1)) for k, v in o["tests"].items()],
                  ["test", "testable", "verdict", "seeds", "note", "seconds"])]
    T = o["tests"]
    if "orbit" in T and "maps" in T["orbit"]:
        L.append("\n## Orbit collisions (candidate 3)\n\n")
        L.append(md_table([dict(map=m, collision_law_max_rel_err=_fmt(v["collision_law"]["max_rel_err"]),
                                law=_mark(v["collision_law"]["pass_"]), image_seen=_fmt(v["overall_image_seen"]),
                                agreement=_fmt(v["overall_agreement"]), blocks_to_detect=v["blocks_to_detect"],
                                blocks_to_cover_half=v["blocks_to_cover_half_test"]) for m, v in T["orbit"]["maps"].items()],
                          ["map", "collision_law_max_rel_err", "law", "image_seen", "agreement", "blocks_to_detect", "blocks_to_cover_half"]))
        L.append("\nPer piece type (share of seen patterns whose mapped image is also seen; outcome agreement on collisions):\n\n")
        L.append(md_table([dict(map=m, piece=p, patterns=d["patterns"], image_seen=_fmt(d["image_seen"]), agreement=_fmt(d.get("agreement")))
                           for m, v in T["orbit"]["maps"].items() for p, d in v["per_piece"].items()],
                          ["map", "piece", "patterns", "image_seen", "agreement"]))
        L.append("\nModel errors of never-seen test moves, mirror witness vs placebo:\n\n")
        L.append(md_table(T["orbit"]["model"]["sweep"], ["size", "seed", "eligible", "with_mirror_witness", "err_with_mirror",
                                                          "err_without_mirror", "true_coef", "true_p", "true_pass", "placebo_coef",
                                                          "placebo_p", "placebo_pass"]))
    for name, cols in (("closure", ["size", "seed", "group", "eligible", "derivable", "err_derivable", "err_not", "coef", "p", "pass_"]),
                       ("diversity", ["size", "seed", "eligible", "coef_sum", "p", "pass_", "counts_given_diversity_coef", "counts_given_diversity_p"]),
                       ("holonomy", ["size", "seed", "n", "err_flat", "err_curved", "coef", "p", "pass_"])):
        if name in T and T[name].get("sweep"):
            L.append(f"\n## {name}\n\n" + md_table(T[name]["sweep"], cols))
    if "popper" in T and T["popper"].get("rows"):
        L.append("\n## Falsification learner vs trained model\n\n")
        L.append(md_table([dict(test=r["test"], size=r["size"], popper_err=_fmt(r["popper_err"]), model_err=_fmt(r["model_err"]),
                                abstain=_fmt(r["abstain"]), diff=_fmt(r["diff_model_minus_popper"].get("est")),
                                ci=_fmt(r["diff_model_minus_popper"].get("ci95"))) for r in T["popper"]["rows"]],
                          ["test", "size", "popper_err", "model_err", "abstain", "diff", "ci"]))
    for k, v in T.items():
        if v.get("traceback"):
            L.append(f"\n## {k} failed\n\n```\n{v['traceback']}\n```\n")
    return "".join(L)


def build_candidate_board(ctx):
    c = ctx.cfg
    rows, dom_tally = [], {}
    for dom, s in systems_in_order(c):
        r = unit_result(ctx, f"cand/{dom}/{s}")
        row = dict(system=f"{dom}/{s}")
        for t in CAND_TESTS:
            v = (r or {}).get("tests", {}).get(t)
            row[t] = "pending" if r is None else ("-" if v is None else ("n/t" if v.get("pass_") is None else _mark(v["pass_"])))
            if v is not None and v.get("pass_") is not None:
                dom_tally.setdefault((dom, t), []).append(bool(v["pass_"]))
        cl = unit_result(ctx, f"closure/{dom}/{s}") if dom == "chess" else None
        row["closure_learner"] = "-" if dom != "chess" else ("pending" if cl is None else
                                                            f"W1 {_mark(cl['W1'])}, W2 {_mark(cl['W2'])}")
        if cl is not None:
            dom_tally.setdefault((dom, "closure_learner"), []).append(bool(cl["pass_"]))
        rows.append(row)
    agg = []
    for (dom, t), v in sorted(dom_tally.items()):
        need = c["analysis"]["chess_systems_needed"] if dom == "chess" else 1
        agg.append(dict(domain=dom, test=t, passing=f"{sum(v)}/{len(v)}", verdict="PASS" if sum(v) >= min(need, len(v)) else "FAIL"))
    md = ("# Candidate mechanisms: real-data scoreboard\n\n"
          f"Updated {time.strftime('%Y-%m-%d %H:%M')} by {ctx.host}. n/t = not testable on this system (reason in its report).\n\n"
          + md_table(rows, ["system"] + list(CAND_TESTS) + ["closure_learner"]) + "\n## Per domain\n\n" + (md_table(agg, ["domain", "test", "passing", "verdict"]) if agg else "_none yet_\n")
          + "\nChess counts a test as passed when it holds in at least " + str(c["analysis"]["chess_systems_needed"])
          + " of the testable systems; a science domain has one system. Reports: `reports/candidates/`.\n")
    atomic_write_bytes(ctx.store._lpath("reports/CANDIDATES.md"), md.encode())
    ctx.store.put("reports/CANDIDATES.md")
    return md


UNIT_FUNCS.update(cand=u_candidates)


# ======================================================================================================
# THE CLOSURE LEARNER (the method of the paper). A neurosymbolic world model that predicts the next state by
# deriving it from witnessed transitions, and hands to the neural model only what it cannot derive.
#   1. memory      : the exact pattern (G1) was witnessed -> its most frequent outcome
#   2. symmetry    : a board map g whose (map, piece) cell survived every orbit collision in training, and g(x) was
#                    witnessed -> the mapped outcome of g(x)
#   3. rule cells  : the finest coarser cell (G2 displacement, then G3 direction) that no training example contradicts
#                    (one disagreeing sub-pattern kills a cell for good)
#   4. composition : the move is a chain of witnessed moves on one line, and the composition cell of this piece was
#                    never contradicted in training (it is tested on every training move that is itself derivable)
#   5. neural      : everything else goes to the trained transformer world model
# Outcomes are explicit: the set of changed squares in the mover's frame (the from-square as its own token, the others
# relative to the target square) plus the change of the extra tokens. Castling rights are a separate factor with three
# values per right: kept, cleared, or "no evidence" (the right was already gone, so the example can neither confirm nor
# contradict a rule about it). Evidence that cannot falsify does not count, which is the falsification principle. So a predicted outcome is applied to the test
# position, and the prediction is right only if the whole next state is right.
# ======================================================================================================
_PERM_META = np.r_[0, 3, 4, 1, 2, 5, np.arange(11, 16), np.arange(6, 11), 17, 16]   # black <-> white extra tokens
_FROM_TOK = 0
_T_OUT = np.random.default_rng(4242).integers(1, 2 ** 62, (17 * 17 + 1, 16), dtype=np.int64).astype(np.uint64)
_T_META = np.random.default_rng(4343).integers(1, 2 ** 62, (18, 16), dtype=np.int64).astype(np.uint64)


def norm_states(S, S2):
    """Both states in the mover's frame (side to move = White, board seen from its side)."""
    S = np.asarray(S).astype(np.int16)
    S2 = np.asarray(S2).astype(np.int16)
    black = S[:, 64] != 1
    out = []
    for X in (S, S2):
        Y = X.copy()
        b = Y[black]
        sq = b[:, :64][:, np.arange(64) ^ 56]
        sq = np.where(sq == 0, 0, np.where(sq <= 6, sq + 6, sq - 6))
        meta = b[:, 64:][:, _PERM_META]
        meta[:, 0] = 1 - meta[:, 0]
        Y[black] = np.hstack([sq, meta])
        out.append(Y)
    return out[0], out[1], black


def _rel_tok(sq, ts):
    return (sq // 8 - ts // 8 + 8) * 17 + (sq % 8 - ts % 8 + 8) + 1


def outcome_of(Sn, S2n, fsn, tsn):
    """Explicit outcome classes (uint64 hashes) of items already in the mover's frame."""
    n = len(Sn)
    diff = Sn[:, :64] != S2n[:, :64]
    rows, cols = np.nonzero(diff)
    tok = np.where(cols == fsn[rows], _FROM_TOK, _rel_tok(cols, tsn[rows]))
    h = np.zeros(n, np.uint64)
    np.add.at(h, rows, _T_OUT[tok, S2n[rows, cols]])
    dm = (S2n[:, 64:] - Sn[:, 64:]) % 16
    dm[:, 5] = S2n[:, 69]
    dm[:, 1:5] = 0                       # castling rights: separate factor (castle_actions)
    mh = np.zeros(n, np.uint64)
    for k in range(18):
        mh += _T_META[k, dm[:, k]]
    return h ^ (mh * np.uint64(0x9E3779B97F4A7C15)), dm


def castle_actions(Sn, S2n):
    """Per item and right (mover's frame: own king side, own queen side, opponent king side, opponent queen side):
    0 = no evidence (right already gone), 1 = kept, 2 = cleared."""
    b, a = Sn[:, 65:69] > 0, S2n[:, 65:69] > 0
    return np.where(~b, 0, np.where(a, 1, 2)).astype(np.int8)


def _merge_actions(acts):
    """Majority of the informative actions per right (0 if none); conflict = both 1 and 2 seen."""
    acts = np.asarray(acts).reshape(-1, 4)
    keep, clr = (acts == 1).sum(0), (acts == 2).sum(0)
    return tuple(int(x) for x in np.where(clr > keep, 2, np.where(keep > 0, 1, 0))), bool(((keep > 0) & (clr > 0)).any())


def explicit_outcome(Sn_row, S2n_row, fsn, tsn):
    """One item's outcome as Python data: (sorted ((token, code), ...), meta-change tuple)."""
    ch = np.flatnonzero(Sn_row[:64] != S2n_row[:64])
    toks = tuple(sorted((_FROM_TOK if c == fsn else int(_rel_tok(c, tsn)), int(S2n_row[c])) for c in ch))
    dm = ((S2n_row[64:].astype(int) - Sn_row[64:].astype(int)) % 16)
    dm[5] = int(S2n_row[69])
    dm[1:5] = 0
    return toks, tuple(int(x) for x in dm)


def hash_outcome(o):
    toks, dm = o
    h = 0
    for t, c in toks:
        h = (h + int(_T_OUT[t, c])) % (1 << 64)
    mh = 0
    for k, v in enumerate(dm):
        mh = (mh + int(_T_META[k, v])) % (1 << 64)
    return h ^ ((mh * 0x9E3779B97F4A7C15) % (1 << 64))


def apply_outcome(Sn_row, fsn, tsn, o, cact=(0, 0, 0, 0)):
    """Predicted next state (mover's frame) of one position under an explicit outcome and castling actions;
    None if it leaves the board."""
    toks, dm = o
    X = Sn_row.copy()
    for t, c in toks:
        if t == _FROM_TOK:
            if fsn == 64:
                return None
            sq = fsn
        else:
            dr, df = (t - 1) // 17 - 8, (t - 1) % 17 - 8
            r, f = tsn // 8 + dr, tsn % 8 + df
            if not (0 <= r < 8 and 0 <= f < 8):
                return None
            sq = r * 8 + f
        X[sq] = c
    meta = (X[64:].astype(int) + np.array(dm)) % 16
    meta[5] = dm[5]
    for k in range(4):
        if cact[k] == 2:
            meta[1 + k] = 0
    X[64:] = meta
    return X


def map_actions(cact, name):
    c = list(cact)
    if name == "file_mirror":
        c = [c[1], c[0], c[3], c[2]]
    return tuple(c)


def map_outcome(o, name):
    """The outcome of the mirrored move, as the map predicts it (file mirror also swaps the two castling sides and
    mirrors the en-passant file)."""
    toks, dm = o
    out = []
    for t, c in toks:
        if t == _FROM_TOK:
            out.append((t, c))
            continue
        dr, df = (t - 1) // 17 - 8, (t - 1) % 17 - 8
        if name == "file_mirror":
            df = -df
        elif name == "rank_mirror":
            dr = -dr
        elif name == "transpose":
            dr, df = df, dr
        out.append(((dr + 8) * 17 + (df + 8) + 1, c))
    dm = list(dm)
    if name == "file_mirror":
        dm[5] = 9 - dm[5] if dm[5] else 0
    return tuple(sorted(out)), tuple(dm)


CL_MAPS = ("file_mirror", "rank_mirror", "transpose")


def _coarse_keys(F):
    fs = np.where(F["fs"] == 64, F["ts"], F["fs"])
    dx, dy = F["ts"] % 8 - fs % 8, F["ts"] // 8 - fs // 8
    g = np.maximum(np.abs(dx), np.abs(dy))
    ux, uy = np.where(g > 0, dx // np.maximum(g, 1), 0), np.where(g > 0, dy // np.maximum(g, 1), 0)
    drop = (F["fs"] == 64).astype(np.int64)
    flags = ((F["promo"] * 2 + F["cap"]) * 2 + F["ep"]) * 2 + F["cas"]
    k2 = (((F["pt"] * 2 + drop) * 32 + dx + 16) * 32 + dy + 16) * 64 + flags
    k3 = (((F["pt"] * 2 + drop) * 4 + ux + 1) * 4 + uy + 1) * 64 + ((np.minimum(F["promo"], 1) * 2 + F["cap"]) * 2 + F["ep"]) * 2 + F["cas"]
    k3 = np.where(drop == 1, k2, k3)   # a drop's "direction" is its square; keep it at the G2 key
    return k2.astype(np.int64), k3.astype(np.int64)


class ClosureLearner:
    """Fit on training items (chunked arrays S, S2, A), predict exact next states of test items."""

    def __init__(self, min_collisions=3, comp_check=4000, seed=0):
        self.min_coll, self.comp_check, self.seed = min_collisions, comp_check, seed

    def _features(self, S, S2, A):
        F, key = chess_raw_keys(S, A)
        Sn, S2n, _ = norm_states(S, S2)
        h, _ = outcome_of(Sn, S2n, F["fs"], F["ts"])
        k2, k3 = _coarse_keys(F)
        return F, key, Sn, S2n, h, castle_actions(Sn, S2n), k2, k3

    def fit(self, chunks):
        keys, cls, k2s, k3s, acts, reps, comp_pool = [], [], [], [], [], {}, []
        rng = np.random.default_rng(self.seed)
        for S, S2, A in chunks:
            F, key, Sn, S2n, h, ca, k2, k3 = self._features(S, S2, A)
            keys.append(key); cls.append(h); k2s.append(k2); k3s.append(k3); acts.append(ca)
            u, first = np.unique(h, return_index=True)
            for hv, i in zip(u.tolist(), first.tolist()):
                if hv not in reps:
                    reps[hv] = explicit_outcome(Sn[i], S2n[i], int(F["fs"][i]), int(F["ts"][i]))
            take = rng.random(len(key)) < min(1.0, self.comp_check / max(len(key), 1) * 4)
            comp_pool.append((Sn[take], S2n[take], {k: v[take] for k, v in F.items()}, key[take]))
        key, cls, k2, k3, act = (np.concatenate(x) for x in (keys, cls, k2s, k3s, acts))
        self.reps = reps
        self.mem = self._table(key, None, cls, act, strict=False)          # 1. memory (modal outcome)
        self.cell2 = self._table(k2, key, cls, act, strict=True)           # 3. rule cells, falsifiable
        self.cell3 = self._table(k3, k2, cls, act, strict=True)
        self.count_cells = [self._table(k2, None, cls, act, strict=False), self._table(k3, None, cls, act, strict=False)]
        # 2. symmetry cells (map, piece): alive iff >= min collisions and every collision agrees
        self.sym_alive, self.sym_stats = {}, {}
        mk = np.array(sorted(self.mem), np.int64)
        Fk = _decode(mk)
        for name in CL_MAPS:
            gk = map_keys(Fk, name)
            for p_ in np.unique(Fk["pt"]).tolist():
                n_c = agree = 0
                for x, g in zip(mk[Fk["pt"] == p_].tolist(), gk[Fk["pt"] == p_].tolist()):
                    if g == x or g not in self.mem:
                        continue
                    n_c += 1
                    cx, ax = self.mem[x][:2]
                    cg, ag = self.mem[g][:2]
                    ok = hash_outcome(map_outcome(self.reps[cx], name)) == cg
                    ok = ok and all(a == 0 or b_ == 0 or a == b_ for a, b_ in zip(map_actions(ax, name), ag))
                    agree += int(ok)
                self.sym_stats[(name, int(p_))] = dict(collisions=n_c, agree=agree)
                self.sym_alive[(name, int(p_))] = n_c >= self.min_coll and agree == n_c
        # 4. composition cells per piece, tested on training moves derivable from OTHER witnessed moves
        self.edges = {}
        for k_, v in self.mem.items():
            d = _decode(np.array([k_]))
            if int(d["cas"][0]) or int(d["fs"][0]) == 64 or int(d["promo"][0]):
                continue
            self.edges.setdefault((int(d["pt"][0]), int(d["fs"][0]), int(d["ts"][0]), int(d["cap"][0])), v)
        self.comp_alive, self.comp_stats, tested = {}, {}, {}
        for Sn, S2n, F, key in comp_pool:
            for j in range(len(key)):
                p_ = int(F["pt"][j])
                if tested.get(p_, 0) >= self.comp_check:
                    continue
                pred = self._compose(Sn[j], F, j, exclude_direct=True)
                if pred is None:
                    continue
                tested[p_] = tested.get(p_, 0) + 1
                st = self.comp_stats.setdefault(p_, dict(tested=0, right=0))
                st["tested"] += 1
                st["right"] += int(np.array_equal(pred, S2n[j]))
        for p_, st in self.comp_stats.items():
            self.comp_alive[p_] = st["tested"] >= self.min_coll and st["right"] == st["tested"]
        return self

    @staticmethod
    def _table(cell, sub, cls, act, strict):
        """cell -> (outcome class, castling actions, distinct sub-patterns). strict: keep only cells whose distinct
        sub-patterns all share one outcome and never conflict on a castling right (one counterexample kills)."""
        cell = cell.astype(np.int64)
        o = np.lexsort((cls, cell))
        c_s, h_s, a_s = cell[o], cls[o], act[o]
        uc, start = np.unique(c_s, return_index=True)
        ends = np.r_[start[1:], len(c_s)]
        n_sub = {}
        if sub is not None:
            pr = np.unique(np.stack([cell, sub.astype(np.int64)], 1), axis=0)
            u2, cnt2 = np.unique(pr[:, 0], return_counts=True)
            n_sub = dict(zip(u2.tolist(), cnt2.tolist()))
        out = {}
        for k_, s0, e0 in zip(uc.tolist(), start.tolist(), ends.tolist()):
            hs = h_s[s0:e0]
            u, cn = np.unique(hs, return_counts=True)
            if strict and len(u) > 1:
                continue
            ca, conflict = _merge_actions(a_s[s0:e0])
            if strict and conflict:
                continue
            out[k_] = (int(u[np.argmax(cn)]), ca, n_sub.get(k_, 1))
        return out

    def _compose(self, Sn_row, F, j, exclude_direct=False):
        """Derive the move as a chain of witnessed moves of the same piece on one line, applied with a pass in between
        (so the side to move is the same for every step). Shortest chain; intermediate steps must be non-captures."""
        fs, ts, p_, cap = int(F["fs"][j]), int(F["ts"][j]), int(F["pt"][j]), int(F["cap"][j])
        if fs == 64 or int(F["cas"][j]) or int(F["promo"][j]):
            return None
        dx, dy = ts % 8 - fs % 8, ts // 8 - fs // 8
        k = max(abs(dx), abs(dy))
        if k < 2 or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
            return None
        ux, uy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        ray = [fs + i * (uy * 8 + ux) for i in range(k + 1)]
        prev = [None] * (k + 1)
        dist = [0] + [99] * k
        for b in range(1, k + 1):
            for a in range(b):
                if exclude_direct and a == 0 and b == k:
                    continue
                e = self.edges.get((p_, ray[a], ray[b], cap if b == k else 0))
                if e is not None and dist[a] + 1 < dist[b]:
                    dist[b], prev[b] = dist[a] + 1, a
        if dist[k] >= 99 or dist[k] < 2:
            return None
        hops, b = [], k
        while b:
            hops.append((prev[b], b))
            b = prev[b]
        X = Sn_row.copy()
        for n_, (a, b) in enumerate(reversed(hops)):
            cls_, ca = self.edges[(p_, ray[a], ray[b], cap if b == k else 0)][:2]
            X = apply_outcome(X, ray[a], ray[b], self.reps[cls_], ca)
            if X is None:
                return None
            if n_ < len(hops) - 1:          # the opponent passes: same side to move, en-passant cleared
                X[64], X[69] = 1, 0
        return X

    def predict(self, S, S2, A, use=("memory", "symmetry", "rules", "composition", "count"), coarse="falsify"):
        """Returns (right: bool per item, source: int per item; -1 = abstain -> neural). coarse='count' replaces the
        rule cells by the most frequent outcome of the coarse pattern (the back-off baseline, no falsification)."""
        F, key = chess_raw_keys(S, A)
        Sn, S2n, _ = norm_states(S, S2)
        k2, k3 = _coarse_keys(F)
        n = len(key)
        right = np.zeros(n, bool)
        src = np.full(n, -1, np.int64)
        gks = {name: map_keys(F, name) for name in CL_MAPS}
        for j in range(n):
            o, ca, s_ = None, None, -1
            kj = int(key[j])
            if "memory" in use and kj in self.mem:
                o, ca, s_ = self.reps[self.mem[kj][0]], self.mem[kj][1], 0
            if o is None and "symmetry" in use:
                for name in CL_MAPS:
                    gk = int(gks[name][j])
                    if self.sym_alive.get((name, int(F["pt"][j]))) and gk in self.mem:
                        o, ca, s_ = map_outcome(self.reps[self.mem[gk][0]], name), map_actions(self.mem[gk][1], name), 1
                        break
            if o is None and "rules" in use:
                for lvl, k_ in ((2, int(k2[j])), (3, int(k3[j]))):
                    c = (self.cell2 if lvl == 2 else self.cell3).get(k_) if coarse == "falsify" else self.count_cells[lvl - 2].get(k_)
                    if c is not None:
                        o, ca, s_ = self.reps[c[0]], c[1], lvl
                        break
            if o is not None:
                X = apply_outcome(Sn[j], int(F["fs"][j]), int(F["ts"][j]), o, ca)
                right[j] = X is not None and np.array_equal(X, S2n[j])
                src[j] = s_
                continue
            if "composition" in use and self.comp_alive.get(int(F["pt"][j])):
                X = self._compose(Sn[j], F, j)
                if X is not None:
                    right[j] = np.array_equal(X, S2n[j])
                    src[j] = 4
                    continue
            if "count" in use and coarse == "falsify":   # last symbolic resort: the majority outcome of a dead cell
                for lvl, k_ in ((2, int(k2[j])), (3, int(k3[j]))):
                    c = self.count_cells[lvl - 2].get(k_)
                    if c is not None:
                        X = apply_outcome(Sn[j], int(F["fs"][j]), int(F["ts"][j]), self.reps[c[0]], c[1])
                        right[j] = X is not None and np.array_equal(X, S2n[j])
                        src[j] = 5
                        break
        return right, src

    def fit_counts(self, chunks):
        return self     # the back-off tables are built in fit()


SOURCE_NAMES = {-1: "neural", 0: "memory", 1: "symmetry", 2: "rule G2", 3: "rule G3", 4: "composition", 5: "dead-cell majority"}


def _pool_chunks(DS, idx, chunk=1_000_000):
    for j in _pool_slices(DS, idx, chunk):
        yield np.asarray(DS.pool["S"][j]), np.asarray(DS.pool["S2"][j]), np.asarray(DS.pool["A"][j])


def u_closure_learner(ctx, u):
    """The method against the trained transformer world model and the back-off baseline, every size x test x seed.
    The hybrid answers symbolically whenever it can (memory, symmetry, live rule cells, composition, then the majority
    outcome of a dead cell) and asks the transformer only when no pattern at any level was ever seen. The variant that
    hands dead cells to the transformer is reported as "abstain".
    Pre-registered wins (per system; chess passes with >= 7 of 9):
      W1  hybrid (closure learner + transformer for what it cannot derive) has lower error than the transformer alone:
          cluster-bootstrap CI of (transformer - hybrid) above 0, at the smallest data size on the off-distribution test.
      W2  hybrid beats the back-off hybrid (same memory, coarse outcomes by majority count, no symmetry, no
          composition): CI above 0, off-distribution test, at the SMALLEST size (100 games). That is where the coverage
          law puts the most test moves outside memory, so the only place where the coarse levels can differ.
    Ablations (reported, not judged): without symmetry, without composition, without rule cells."""
    c = ctx.cfg
    dom, s = u.dom, u.sys
    DS = get_ds(ctx, dom, s)
    sizes = planned_sizes(c, dom, s)
    seeds = c["seeds"]["S"]
    nb = c["closure"]["n_boot"]
    rows, learn = [], []
    verdict = {}
    vs = c["closure"].get("verdict_size", {}).get(dom, min(sizes))
    vs = vs if vs in sizes else min(sizes)
    ws = c["closure"].get("w2_size", {}).get(dom, min(sizes))
    ws = ws if ws in sizes else min(sizes)
    w2_row = None
    for size in sizes:
        t0 = time.time()
        idx = np.sort(subset_idx(DOMAINS[dom], DS, size))
        L = ClosureLearner(min_collisions=c["closure"]["min_collisions"], comp_check=c["closure"]["comp_check"])
        L.fit(_pool_chunks(DS, idx))
        fit_s = time.time() - t0
        learn.append(dict(size=size, fit_seconds=fit_s, memory=len(L.mem), cells_G2=len(L.cell2), cells_G3=len(L.cell3),
                          symmetry={f"{a}/{b}": dict(alive=bool(v), **L.sym_stats[(a, b)]) for (a, b), v in L.sym_alive.items()},
                          composition={str(p): dict(alive=bool(L.comp_alive[p]), **L.comp_stats[p]) for p in L.comp_stats}))
        for t in DS.tests:
            T = DS.tests[t]
            arms = {"full": L.predict(T["S"], T["S2"], T["A"]),
                    "backoff": L.predict(T["S"], T["S2"], T["A"], use=("memory", "rules"), coarse="count"),
                    "abstain": L.predict(T["S"], T["S2"], T["A"], use=("memory", "symmetry", "rules", "composition")),
                    "no_symmetry": L.predict(T["S"], T["S2"], T["A"], use=("memory", "rules", "composition", "count")),
                    "no_composition": L.predict(T["S"], T["S2"], T["A"], use=("memory", "symmetry", "rules", "count")),
                    "no_rules": L.predict(T["S"], T["S2"], T["A"], use=("memory", "symmetry", "composition", "count"))}
            model = np.stack([load_eval(ctx, grid_name(dom, s, "S", size, sd))[t]["bin"].astype(float) for sd in seeds])
            m_err = model.mean(0)
            cl = np.asarray(T["block"])
            row = dict(test=t, size=size, transformer_err=float(m_err.mean()), transformer_err_sd=float(model.mean(1).std()))
            for a, (right, src) in arms.items():
                hyb = np.where(src >= 0, (~right).astype(float), m_err)
                row[f"{a}_hybrid_err"] = float(hyb.mean())
                row[f"{a}_alone_err"] = float(np.where(src >= 0, ~right, True).mean())
                row[f"{a}_answered"] = float((src >= 0).mean())
                if a in ("full", "backoff"):
                    row[f"{a}_vs_transformer"] = effect_with_ci(m_err, hyb, cl, cl, n_boot=nb, ratio=False)
            right, src = arms["full"]
            row["by_source"] = {SOURCE_NAMES[k]: dict(share=float((src == k).mean()),
                                                      closure_err=float((~right[src == k]).mean()) if k >= 0 and (src == k).any() else None,
                                                      transformer_err=float(m_err[src == k].mean()) if (src == k).any() else None)
                                for k in SOURCE_NAMES}
            hb = np.where(arms["backoff"][1] >= 0, (~arms["backoff"][0]).astype(float), m_err)
            hf = np.where(src >= 0, (~right).astype(float), m_err)
            row["full_vs_backoff"] = effect_with_ci(hb, hf, cl, cl, n_boot=nb, ratio=False)
            rows.append(row)
            if t == DS.primary_ood and size == vs:
                verdict = row
            if t == DS.primary_ood and size == ws:
                w2_row = row
        log(f"  closure learner {dom}/{s} size {size}: fit {fit_s:.0f} s, total {time.time() - t0:.0f} s")
        del L
        trim_ram()
    w1 = verdict["full_vs_transformer"]["ci95"][0] > 0
    w2 = w2_row["full_vs_backoff"]["ci95"][0] > 0
    out = dict(domain=dom, system=s, W1=bool(w1), W2=bool(w2), pass_=bool(w1 and w2),
               verdict_cell=dict(test=DS.primary_ood, size=vs, w2_size=ws), rows=rows, learner=learn,
               games_to_match=_games_to_match(rows, DS.primary_ood))
    md = closure_report_md(out)
    rel = f"reports/closure/{dom}_{s}.md"
    atomic_write_bytes(ctx.store._lpath(rel), md.encode())
    ctx.store.put(rel)
    out["report"] = rel
    return out


def _games_to_match(rows, test):
    """Data efficiency: for each size n, how many games the transformer needs to reach the hybrid's error at n
    (log-log interpolation of the transformer's curve; None if it never gets there within the grid)."""
    r = sorted([x for x in rows if x["test"] == test], key=lambda x: x["size"])
    sz = np.array([x["size"] for x in r], float)
    te = np.array([x["transformer_err"] for x in r], float)
    out = {}
    for x in r:
        target = x["full_hybrid_err"]
        k = np.flatnonzero(te <= target)
        if not len(k):
            out[str(x["size"])] = None
            continue
        i = k[0]
        if i == 0:
            out[str(x["size"])] = float(sz[0])
            continue
        a, b = np.log(max(te[i - 1], 1e-9)), np.log(max(te[i], 1e-9))
        f = (np.log(max(target, 1e-9)) - a) / (b - a) if b != a else 1.0
        out[str(x["size"])] = float(np.exp(np.log(sz[i - 1]) + f * (np.log(sz[i]) - np.log(sz[i - 1]))))
    return dict(test=test, transformer_games_needed=out,
                ratio={k: (v / float(k) if v else None) for k, v in out.items()})


def closure_report_md(o):
    L = [f"# Closure learner on {o['domain']} / {o['system']}\n\n",
         f"W1 (hybrid beats the transformer): **{_mark(o['W1'])}**. W2 (hybrid beats the back-off hybrid): **{_mark(o['W2'])}**. "
         f"Verdict cell: {o['verdict_cell']}.\n\nGames the transformer needs to match the hybrid (off-distribution test): "
         f"{o['games_to_match']['transformer_games_needed']} (None = not reached within the grid).\n\n## Error of exact next state\n\n",
         md_table([dict(test=r["test"], size=r["size"], transformer=_fmt(r["transformer_err"]), hybrid=_fmt(r["full_hybrid_err"]),
                        alone=_fmt(r["full_alone_err"]), answered=_fmt(r["full_answered"]), backoff_hybrid=_fmt(r["backoff_hybrid_err"]),
                        abstain=_fmt(r["abstain_hybrid_err"]), no_symmetry=_fmt(r["no_symmetry_hybrid_err"]), no_composition=_fmt(r["no_composition_hybrid_err"]),
                        no_rules=_fmt(r["no_rules_hybrid_err"]),
                        gain_ci=_fmt(r["full_vs_transformer"]["ci95"]), vs_backoff_ci=_fmt(r["full_vs_backoff"]["ci95"]))
                   for r in o["rows"]],
                  ["test", "size", "transformer", "hybrid", "alone", "answered", "backoff_hybrid", "abstain", "no_symmetry",
                   "no_composition", "no_rules", "gain_ci", "vs_backoff_ci"]),
         "\n## Where the answers come from (full learner)\n\n",
         md_table([dict(test=r["test"], size=r["size"], source=k, share=_fmt(v["share"]), closure_err=_fmt(v["closure_err"]),
                        transformer_err_same_items=_fmt(v["transformer_err"])) for r in o["rows"] for k, v in r["by_source"].items()],
                  ["test", "size", "source", "share", "closure_err", "transformer_err_same_items"]),
         "\n## What the learner found in training\n\n"]
    for l in o["learner"]:
        L.append(f"Size {l['size']}: {l['memory']} exact patterns, {l['cells_G2']} live G2 cells, {l['cells_G3']} live G3 cells, "
                 f"fit {l['fit_seconds']:.0f} s.\n\n")
        L.append(md_table([dict(cell=k, alive=_mark(v["alive"]), collisions=v["collisions"], agree=v["agree"]) for k, v in l["symmetry"].items()],
                          ["cell", "alive", "collisions", "agree"]))
        L.append(md_table([dict(piece=k, alive=_mark(v["alive"]), tested=v["tested"], right=v["right"]) for k, v in l["composition"].items()],
                          ["piece", "alive", "tested", "right"]) + "\n")
    return "".join(L)


UNIT_FUNCS.update(closure=u_closure_learner)

'''
    _path = os.path.join(WORK, "code", "wc_lib.py")
    os.makedirs(os.path.dirname(_path), exist_ok=True)
    with open(_path, "w") as _f:
        _f.write(LIB_SRC)
    _spec = importlib.util.spec_from_file_location("wc_lib", _path)
    wc = importlib.util.module_from_spec(_spec)
    sys.modules["wc_lib"] = wc
    _spec.loader.exec_module(wc)
    print(f"library loaded: {len(LIB_SRC.splitlines())} lines", flush=True)
    return (wc,)


@app.cell
def _(CFG, HOST, NB_DIR, WORK, mo, os, wc):
    # ---- HUGGING FACE BUCKET: credentials and a write/list/read/delete probe. The notebook stops here if it fails.
    # Credentials: molab secrets / environment HF_BUCKET (e.g. "yourname/yourbucket" or the bucket URL) and HF_TOKEN
    # (a token with write access). Or a file hf.json = {"bucket": "...", "token": "..."} in the notebook folder,
    # the work folder or your home folder; that file is never uploaded.
    # Settings you supply: HF_BUCKET and HF_TOKEN (see the README).
    # They are read from the environment; nothing is stored in this file.
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    HF_BUCKET, _token, _src = wc.find_credentials(WORK, NB_DIR)
    _local = os.environ.get("WC_LOCAL_BUCKET")  # offline tests only: a folder stands in for the bucket
    STORE = wc.Store(WORK, HF_BUCKET, _token, prefix=CFG["bucket_prefix"], local_dir=_local or None)
    BUCKET_OK, _msg = STORE.probe(HOST)
    _where = f"local test folder {_local}" if _local else f"hf://buckets/{HF_BUCKET}/{CFG['bucket_prefix']}/"
    print(f"bucket {_where}: {'OK' if BUCKET_OK else 'NOT USABLE'} - {_msg} (credentials from {_src})", flush=True)
    mo.stop(not BUCKET_OK, mo.md(
        f"**Stopped: the Hugging Face bucket is not usable ({_msg}).** Every result must go to the bucket, so nothing "
        "runs without it. Set `HF_BUCKET` and `HF_TOKEN` in the molab secrets (or put `hf.json` next to the notebook) "
        "and run the notebook again."))
    return BUCKET_OK, HF_BUCKET, STORE


@app.cell
def _(BUCKET_OK, CFG, WORK, mo, os, torch, wc):
    # ---- HARDWARE AND MEMORY PLAN ------------------------------------------------------------------------------
    import psutil
    _ram = psutil.virtual_memory().total / 1e9
    if torch.cuda.is_available():
        _p = torch.cuda.get_device_properties(0)
        _vram = _p.total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(70.0 / _vram, 0.95))  # 70 GB budget
        _gpu = f"{_p.name}, {_vram:.0f} GB (capped at {min(70.0, 0.95 * _vram):.0f} GB)"
    else:
        _gpu = "none (CPU only: fine for the offline test, far too slow for the real runs)"
    WORKERS = max(1, min((os.cpu_count() or 2) - 1, 12))
    _std = CFG["chess"]["n_games"]["standard"]
    _plan = [
        ("chess pool (standard, largest)", f"{_std * 80 * 213 / 1e9:.1f} GB on disk, memory-mapped; training copies only the "
                                           f"chosen subset to the GPU ({_std * 0.9 * 80 * 167 / 1e9:.1f} GB at most)"),
        ("chess parsing", f"{WORKERS} worker processes; game texts in RAM about {_std * 3e-6:.1f} GB"),
        ("rivers", "29 GB archive streamed once, kept as ~0.5 GB of arrays; GPU holds all basins (< 1 GB)"),
        ("air", "20 MB of arrays"), ("chemistry", "about 1 GB of token arrays"),
        ("analyses", "regressions on at most 300k items; RAM guard stops a unit at 26 GB before the 30 GB limit"),
        ("disk", f"peak about 60 GB (Caravan archive + chess pools); free now {wc.disk_free_gb(WORK):.0f} GB"),
    ]
    mo.md(f"**Machine.** RAM {_ram:.0f} GB, GPU {_gpu}, {os.cpu_count()} CPUs, {WORKERS} parsing workers.\n\n"
          + "| what | memory plan |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in _plan))
    return (WORKERS,)


@app.cell
def _(BUCKET_OK, CFG, HOST, STORE, T_START, WORKERS, WORK, os, wc):
    # ---- RUN: takes units in order until nothing is left (molab has no session limit; session_hours is off) ----
    wc.set_logfile(os.path.join(WORK, "logs", f"{HOST}.log"))
    CTX = wc.make_ctx(WORK, CFG, STORE, HOST, T_START + CFG["session_hours"] * 3600, WORKERS)
    CTX.log_rel = f"logs/{HOST}.log"
    RAN = wc.run_all(CTX)
    STORE.put(CTX.log_rel)
    print(f"this session ran {len(RAN)} units: " + ", ".join(f"{n} ({s})" for n, s in RAN[:40]), flush=True)
    return CTX, RAN


@app.cell
def _(CFG, CTX, RAN, mo, wc):
    # ---- SCOREBOARD: rebuilt from the bucket, so it includes the work of every machine ---------------------------
    SCORE_MD = wc.build_scoreboard(CTX)
    CAND_MD = wc.build_candidate_board(CTX) if CFG.get("candidates", {}).get("enabled") else ""
    mo.vstack([mo.md(SCORE_MD), mo.md(CAND_MD)])
    return (SCORE_MD,)


@app.cell(hide_code=True)
def _(CFG, HF_BUCKET, SCORE_MD, mo):
    mo.md(
        f"""
**Where everything is.** `hf://buckets/{HF_BUCKET}/{CFG['bucket_prefix']}/`

- `reports/SCOREBOARD.md`: verdicts per hypothesis, system and domain; unit status; failures and their likely cause;
  the measured time projection.
- `reports/CANDIDATES.md` and `reports/candidates/`: real-data tests of the candidate mechanisms (orbit symmetry,
  generative closure, diversity law, holonomy, falsification learner), one report per system.
- `reports/closure/`: the closure learner (the method) against the transformer world model and the back-off model,
  with ablations and where each answer came from.
- `reports/systems/`: one report per system and stage, with every number, the full sweep and a diagnosis table for
  each hypothesis (each check shows the measured value, its threshold, what it means and what to try next).
- `results/<unit>.json` and `results/<unit>.error.json` (traceback, RAM, VRAM, disk, likely cause).
- `evals/`, `models/`, `logs/`.

Run the notebook again (here or on another machine) to continue; finished units are skipped.
"""
    )
    return


if __name__ == "__main__":
    app.run()
