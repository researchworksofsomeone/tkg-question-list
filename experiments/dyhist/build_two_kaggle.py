"""Two Kaggle notebooks (two notebooks that run in parallel, each using both T4s). They share one queue in the bucket: each starts
with its own runs, one per GPU, and takes over open runs of the other when it is done."""
import json,re
R=''; L=R+'experiments/dyhist/'; Q=R+'experiments/question_list/'
src=open(R+'notebooks/dyhist_list_molab.py').read(); a="    LIB_SRC = r'''\n"; i=src.index(a)+len(a); lib=src[i:src.index("'''\n    import types as _types",i)]+'\n\n'+open(Q+'lib_norev.py').read()
work=open(L+'worker_two.py').read(); assert "'''" not in work and "'''" not in lib
NR=[f'logcl_norev18_{x}_seed0' for x in('released','strict')]; NC=[f'logcl_norev18ctrl_{x}_seed0' for x in('released','strict')]; DY=[f'dyhist_one_{x}_seed0' for x in('released','strict')]
HOW='''**How to run it on Kaggle**
1. Create a notebook, File, Import Notebook, and choose this file. Set HF_BUCKET and HF_TOKEN first.
2. Settings, Accelerator: **GPU T4 x2**. Settings, **Internet: On**.
3. Press **Save Version**, then **Save & Run All (Commit)**. You can close the browser.

**Start both notebooks at the same time.** Each trains on both GPUs, one run per GPU, and starts the next run as soon as a GPU is free. The two share one
list of six runs in the bucket: when a notebook has finished its own runs, it takes the ones the other has not started. No run is trained twice.
Either notebook also works alone.

**Time:** TIME_TEXT
The preflight cell prints the measured GPU memory and minutes per epoch before training. If Kaggle ends the session (12-hour limit), run the notebook again:
finished runs are skipped and stopped runs continue from their last save, at most about 10 minutes back.
Results: `hf://buckets/<HF_BUCKET>/listcontrols_kaggle2/`.
In the log, the folder names YAGO and WIKI stand for `norev18` and `norev18ctrl`, and SMALL for one-row ICEWS14: the authors' loaders accept only fixed names.
'''
T1='about 8 to 14 hours with both notebooks running, so it may need a second start. This is scaled from the measured speed of DyHist on the T4; LogCL has not been timed on this GPU. The two DyHist runs should take about 2.5 hours.'
NB={'logcl_reverse_kaggle':('# LogCL on one-row ICEWS18 without same-day reverse events, and its control',NR+NC+DY,'''
**The question.** With every event stored once, LogCL still gained 1.75 MRR from the question list on ICEWS18. 74% of that gain sits on questions whose
reverse (the same two actors swapped, any relation) is asked the same day. This notebook deletes those reverses and retrains LogCL with and without the list.
- `norev18`: of every pair of actors with events in both directions on a day, one direction is kept, chosen at random.
- `norev18ctrl`: the control. As many events are deleted each day, but only from events without a reverse.

**Fixed before any run:** run log #229. A miss is reported as a miss.
'''),
'dyhist_onerow_kaggle':('# DyHist on ICEWS14 with one row per event',DY+NC+NR,'''
**The question.** On the original ICEWS14 the question list is worth 7.30 MRR to DyHist. This notebook retrains DyHist with and without the list on our split
that stores each event once. If the mirrored rows are the cause, most of the gain should disappear.

**Fixed before any run:** run log #229. A miss is reported as a miss.
''')}
C1='''# ---- SETUP: work folder, bucket, GPU check, process launcher ----
import os, subprocess, sys, threading, time
WORK = os.environ.get("EV_WORK") or ("/kaggle/working/ex_work" if os.path.isdir("/kaggle/working") else os.path.abspath("ex_work"))
os.makedirs(WORK, exist_ok=True)
SMOKE = os.environ.get("EV_SMOKE") == "1"   # offline test hook only; never set on Kaggle
if not SMOKE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=1.5"], check=True)
# Settings you supply: HF_BUCKET and HF_TOKEN (see the README), or EV_LOCAL_BUCKET for a local folder.
os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
os.environ.update(EV_WORK=WORK, EV_PREFIX="listcontrols_kaggle2_smoke" if SMOKE else "listcontrols_kaggle2", PYTHONUNBUFFERED="1")
_q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True) if not SMOKE else None
GPUS = [l for l in _q.stdout.splitlines() if l.strip()] if _q else ["test"] * int(os.environ.get("EV_SMOKE_GPUS", "1"))
if not GPUS:
    raise RuntimeError("No GPU found. In Kaggle: Settings, Accelerator, GPU T4 x2, then run again.")
print("GPUs:", GPUS)
# The six runs, in the order in which this notebook takes them.
UNITS = %s
if SMOKE and os.environ.get("EV_SMOKE_UNITS"):
    UNITS = os.environ["EV_SMOKE_UNITS"].split(",")


def start(gpu, *args):
    """Start worker.py on one GPU and print its log here."""
    p = subprocess.Popen([sys.executable, os.path.join(WORK, "worker.py"), *args], cwd=WORK, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
    def show():
        for line in p.stdout:
            if not line.startswith(("activate function", "use layer", "./data", "# Sanity Check")):   # prints of the authors' code
                print(line, end="", flush=True)
    p.reader = threading.Thread(target=show, daemon=True); p.reader.start()
    return p


def finish(p):
    p.wait(); p.reader.join()
    return p.returncode
'''
C2="# ---- LIBRARY: bucket, claims, exact resume, LogCL and DyHist harness, data ----\nLIB_SRC = r'''\n"+lib+"'''\nopen(os.path.join(WORK, \"ev.py\"), \"w\").write(LIB_SRC)\n"
C3="# ---- WORKER: runs in its own process, one per GPU ----\nWORKER_SRC = r'''\n"+work+"'''\nopen(os.path.join(WORK, \"worker.py\"), \"w\").write(WORKER_SRC)\n"
C4='''# ---- BUCKET TEST, CODE AND DATA, PREFLIGHT: everything that could fail is checked here, before training ----
if finish(start(0, "setup")) != 0:
    raise RuntimeError("setup failed; the full error is printed above. Nothing was trained.")
_kinds = sorted({u.split("_")[0] for u in UNITS})
if len(GPUS) >= 2:
    _p = [start(g, "preflight", k) for g, k in enumerate(_kinds)]
    _c = [finish(p) for p in _p]
else:
    _c = [finish(start(0, "preflight", k)) for k in _kinds]
if any(_c):
    raise RuntimeError("The preflight failed; the full error is printed above. Nothing was trained.")
'''
C5='''# ---- TRAINING: one run per GPU at any time; a free GPU takes the next open run ----
LOCK, CODES = threading.Lock(), {}


def lane(gpu, queue):
    while True:
        with LOCK:
            if not queue or any(c not in (0, 3) for c in CODES.values()):   # stop starting runs after an error
                return
            u = queue.pop(0)
        CODES[u] = finish(start(gpu, "run", u))


def train(units):
    lanes = [threading.Thread(target=lane, args=(g, units)) for g in range(min(2, len(GPUS)))]
    for t in lanes:
        t.start()
    for t in lanes:
        t.join()
    if any(c not in (0, 3) for c in CODES.values()):
        raise RuntimeError(f"Failed: {[u for u, c in CODES.items() if c not in (0, 3)]}. The full error is printed above and saved in the bucket.")
    return [u for u in UNITS if CODES.get(u) == 3]


_held = train(list(UNITS))
if _held:   # held by the other notebook, or by a session that stopped a moment ago: after 16 minutes a stopped session's runs are free
    print("Held by another session:", _held, "- checking once more in 16 minutes", flush=True)
    time.sleep(1 if SMOKE else 960)
    _held = train(_held)
print("All six runs are finished." if not _held else f"Still running in the other notebook: {_held}")
'''
C6='''# ---- REPORT: test, time-aware filtered MRR x100, ties counted half ----
from IPython.display import Markdown, display
if finish(start(0, "report", *UNITS)) != 0:
    raise RuntimeError("The report failed; all results are saved in the bucket.")
display(Markdown(open(os.path.join(WORK, "report.md")).read()))
'''
def write(o,cl):
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python'),
        kaggle=dict(accelerator='nvidiaTeslaT4',isGpuEnabled=True,isInternetEnabled=True,language='python',sourceType='notebook')),
        cells=[dict(cell_type=t,id=f'c-{k}',metadata={},source=s.splitlines(keepends=True),**({'outputs':[],'execution_count':None} if t=='code' else {})) for k,(t,s) in enumerate(cl)])
    json.dump(nb,open(o,'w'),indent=1); print('built',o)
compile(lib,'lib','exec'); compile(work,'worker','exec')
for f,(title,units,what) in NB.items():
    cells=[('markdown',title+'\n\n'+HOW.replace('TIME_TEXT',T1)+what)]+[('code',c) for c in (C1%json.dumps(units,indent=4),C2,C3,C4,C5,C6)]
    for t,c in cells:
        if t=='code': compile(c,'cell','exec')
    write(R+f'notebooks/{f}.ipynb',cells)
