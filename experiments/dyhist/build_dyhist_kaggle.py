"""Kaggle version of the DyHist notebook (Kaggle, not molab). Same library as dyhist_list_molab.py. With two GPUs the two
versions train at the same time, one process per GPU; with one GPU they run one after the other."""
import json,re,sys
R=''; L=R+'experiments/dyhist/'
src=open(R+'notebooks/dyhist_list_molab.py').read()
i=src.index("    LIB_SRC = r'''\n")+len("    LIB_SRC = r'''\n"); lib=src[i:src.index("'''\n    import types as _types",i)]
work=open(L+'worker_dyhist.py').read(); assert "'''" not in work and "'''" not in lib
H=('''# DyHist on ICEWS14, with and without the question list of the day

**How to run it on Kaggle**
1. Create a notebook, File, Import Notebook, and choose this file. Set HF_BUCKET and HF_TOKEN first.
2. Settings, Accelerator: **GPU T4 x2** (not P100). Settings, **Internet: On**.
3. Press **Save Version**, then **Save & Run All (Commit)**. It then runs on Kaggle's side and you can close the browser. Run All in the editor also works.

With two GPUs the two versions train at the same time, one on each GPU. Each needs about 6 GB of the 15 GB.

DyHist (Findings of EMNLP 2026) is the authors' code at a pinned commit with their released ICEWS14 settings.
- `released`: for each day the model receives every question of that day, as in the authors' code.
- `strict`: the same layers, loss and schedule, but each question sees only itself.

**Fixed before any result** (run log #222): the list should be worth at least 3 MRR, with at least 70% of it in the nine relations
that ICEWS stores twice. A miss is reported as a miss.

**Time:** roughly 5 to 17 hours, so it may need two sessions. This is an estimate, because DyHist has not been timed on this GPU. The preflight cell prints the measured GPU memory
and minutes per epoch before training starts.
Training ends by the authors' own rule: 8 epochs without a new best validation score, 80 epochs at most.

**If Kaggle ends the session** (its limit is 12 hours), run the notebook again in the same way. Finished work is skipped, and a stopped run
continues from its last save, at most about 10 minutes back. Results: `hf://buckets/<HF_BUCKET>/listcontrols_dyhist/`.
''')
C1='''# ---- SETUP: work folder, bucket, helper files, GPU check ----
import os, subprocess, sys, threading, time
WORK = os.environ.get("EV_WORK") or ("/kaggle/working/ex_work" if os.path.isdir("/kaggle/working") else os.path.abspath("ex_work"))
os.makedirs(WORK, exist_ok=True)
SMOKE = os.environ.get("EV_SMOKE") == "1"   # offline test hook only; never set on Kaggle
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=1.5"], check=True) if not SMOKE else None
# Settings you supply: HF_BUCKET and HF_TOKEN (see the README), or EV_LOCAL_BUCKET for a local folder.
os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
os.environ.update(EV_WORK=WORK, EV_PREFIX="listcontrols_dyhist_smoke" if SMOKE else "listcontrols_dyhist", PYTHONUNBUFFERED="1")
_q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True) if not SMOKE else None
GPUS = [l for l in _q.stdout.splitlines() if l.strip()] if _q else ["test"] * int(os.environ.get("EV_SMOKE_GPUS", "1"))
if not GPUS:
    raise RuntimeError("No GPU found. In Kaggle: Settings, Accelerator, GPU T4 x2, then Run All.")
print("GPUs:", GPUS)


def start(gpu, *args):
    """Start worker.py on one GPU and print its log here."""
    p = subprocess.Popen([sys.executable, os.path.join(WORK, "worker.py"), *args], cwd=WORK, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
    def show():
        for line in p.stdout:
            print(line, end="", flush=True)
    p.reader = threading.Thread(target=show, daemon=True); p.reader.start()
    return p


def finish(p):
    p.wait(); p.reader.join()
    return p.returncode
'''
C2="# ---- LIBRARY: bucket, claims, exact resume, the DyHist harness ----\nLIB_SRC = r'''\n"+lib+"'''\nopen(os.path.join(WORK, \"ev.py\"), \"w\").write(LIB_SRC)\n"
C3="# ---- WORKER: runs in its own process, one per GPU ----\nWORKER_SRC = r'''\n"+work+"'''\nopen(os.path.join(WORK, \"worker.py\"), \"w\").write(WORKER_SRC)\n"
C4='''# ---- BUCKET TEST, CODE AND DATA, PREFLIGHT: everything that could fail is checked here, before training ----
for _step in ("setup", "preflight"):
    if finish(start(0, _step)) != 0:
        raise RuntimeError(f"{_step} failed; the full error is printed above. Nothing was trained.")
'''
C5='''# ---- TRAINING: both versions, one per GPU (one after the other if there is only one GPU) ----
ARMS = ["released", "strict"]
CODES = {}
if len(GPUS) >= 2:
    _p = {a: start(g, "run", a) for g, a in enumerate(ARMS)}
    CODES = {a: finish(p) for a, p in _p.items()}
else:
    for a in ARMS:
        CODES[a] = finish(start(0, "run", a))
if any(CODES.values()):
    raise RuntimeError(f"Failed: {[a for a, c in CODES.items() if c]}. The full error is printed above and saved in the bucket.")
'''
C6='''# ---- REPORT: ICEWS14 test, time-aware filtered MRR x100, ties counted half ----
import json
import numpy as np
from IPython.display import Markdown, display
_r = {a: json.load(open(os.path.join(WORK, "results", f"dyhist_orig_{a}_seed0.json"))) for a in ARMS}
_l = ["| version | MRR, both directions | MRR, object direction | Hits@1/3/10 | best epoch | epochs run |", "|---|---|---|---|---|---|"]
for a in ARMS:
    t = _r[a]["test"]
    _l.append(f"| {a} | {100 * t['half_mrr']:.2f} | {100 * t['object_mrr']:.2f} | {100 * t['h1']:.1f} / {100 * t['h3']:.1f} / {100 * t['h10']:.1f} | {_r[a]['best_epoch']} | {_r[a]['epochs']} |")
_g = 100 * (_r["released"]["test"]["half_mrr"] - _r["strict"]["test"]["half_mrr"])
display(Markdown("\\n".join(_l) + f"\\n\\n**The question list is worth {_g:+.2f} MRR** (both directions, one seed). The share in the nine twice-stored relations is computed from the saved arrays."))
'''
cells=[('markdown',H)]+[('code',c) for c in (C1,C2,C3,C4,C5,C6)]
def write(o,cl):
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python'),
        kaggle=dict(accelerator='nvidiaTeslaT4',isGpuEnabled=True,isInternetEnabled=True,language='python',sourceType='notebook')),
        cells=[dict(cell_type=t,id=f'dyhist-{k}',metadata={},source=s.splitlines(keepends=True),**({'outputs':[],'execution_count':None} if t=='code' else {})) for k,(t,s) in enumerate(cl)])
    json.dump(nb,open(o,'w'),indent=1); print('built',o)
for t,c in cells:
    if t=='code': compile(c,'cell','exec')
write(R+'notebooks/dyhist_list_kaggle.ipynb',cells)
