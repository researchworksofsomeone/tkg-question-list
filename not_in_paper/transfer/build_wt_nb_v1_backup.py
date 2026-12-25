"""Builds not_in_paper/notebooks/witness_transfer_molab.py ."""
import re, os

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = "not_in_paper/notebooks"
WTL = open(os.path.join(HERE, "wt_lib.py")).read()
assert "'''" not in WTL
TOKEN = ""
TIMING = open(os.path.join(HERE, "TIMING.txt")).read().strip() if os.path.exists(os.path.join(HERE, "TIMING.txt")) else "Timing to be measured."

INTRO = r'''
    # Witness transfer: one ranker trained on one graph, applied unchanged to every other graph (CPU, 6 datasets)

    **Idea.** If the witness cells are the right coordinates for forecasting, the ranking rule written in them should
    not depend on which world produced the events. So we train the ranker once on a SOURCE graph (GDELT; also ICEWS18
    and YAGO) and apply it, unchanged, to every other graph. Nothing is fitted on a target.

    **Unit-free coordinates.** Time steps are 15 minutes on GDELT, days on ICEWS and years on YAGO/WIKI. The ranker
    therefore reads ages as ratios to the subject's most recent event, counts as shares, and popularity over
    event-count windows. Under any change of time unit these features are bit-identical (tested exactly before
    hand-over). The raw cells (each dataset's own units) are run too, as the control.

    **What runs.**
    - Phase A, per dataset: rule confidences from training questions before the 75% train quantile; 20,000 later
      training questions give the rows; one LambdaRank model per variant (uf_names, uf_nonames, uf_norule,
      raw_names, raw_nonames). These are the in-domain rankers, and those of GDELT, ICEWS18 and YAGO are the sources.
    - Phase B, per dataset: one chronological pass. Every test question is scored by the dataset's own rankers and by
      every source's rankers, on the same candidates. Also:
      - a valid subsample, used only to calibrate each ranker's softmax temperature for the gap predictor;
      - the query-set audit (Proposition 3);
      - a certificate that questions scored alone get exactly the batch scores.

    **Pre-registered tests (run log #132).**
    - KT1: GDELT ranker within 1.0 MRR of in-domain on at least 3 of 5 targets.
    - KT2: beats POSTRA's zero-shot numbers from GDELT on at least 3 of 4 targets.
    - KT3: the Theorem-2 gap predictor rank-correlates with the measured gaps (Spearman at least 0.7), and the
      guaranteed bound holds on every question.
    - KT4: unit-free beats raw by at least 2 points on YAGO and WIKI.
    - KT5: the gap is larger on YAGO/WIKI than on the ICEWS sets.

    **Compute.** CPU only. __TIMING__

    No buttons, no time limit, no retries.
    - Phase A results and each phase-B checkpoint (every 10 minutes) go to the bucket at once.
    - A restart reads finished work back and resumes the running dataset from its last checkpoint.

    **Results.** `hf://buckets/<bucket>/witness_transfer/`:
    - `results/`
    - `reports/REPORT.md`
    - `exports/witness_transfer_results.zip`
'''

CELLS = [f'''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""{INTRO}    """)
    return
''', '''@app.cell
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
''', f"""@app.cell
def _(WORK, importlib, os, sys):
    # ---- LIBRARY (the same file as not_in_paper/transfer/wt_lib.py) ----------------------------------------
    WT_SRC = r'''{WTL}'''
    _dir = os.path.join(WORK, "code")
    os.makedirs(_dir, exist_ok=True)
    with open(os.path.join(_dir, "wt_lib.py"), "w") as _f:
        _f.write(WT_SRC)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    sys.modules.pop("wt_lib", None)
    wt = importlib.import_module("wt_lib")
    print(f"library loaded: wt_lib {{len(WT_SRC.splitlines())}} lines", flush=True)
    return (wt,)
""", '''@app.cell
def _(WORK, os, wt):
    # ---- BUCKET: set HF_BUCKET and HF_TOKEN, or the *_LOCAL_BUCKET folder below. ---------------
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _local = os.environ.get("WT_LOCAL_BUCKET")   # a folder to use instead of a bucket
    STORE = wt.Store(WORK, os.environ["HF_BUCKET"], os.environ["HF_TOKEN"], "witness_transfer",
                     local_dir=os.path.abspath(_local) if _local else None)
    wt.set_logfile(STORE.lpath("logs/run.log"))
    STORE.probe()
    wt.log(f"bucket {'(local test folder)' if _local else os.environ['HF_BUCKET']}/witness_transfer: write, list and delete OK")
    return (STORE,)
''', '''@app.cell
def _(WORK, os, wt):
    # ---- DATA AND PREFLIGHT ------------------------------------------------------------------------------------------
    CFG = dict(wt.CFG)
    if os.environ.get("WT_CKPT_MIN"):        # test hook: checkpoint more often
        CFG["ckpt_every_min"] = float(os.environ["WT_CKPT_MIN"])
    if os.environ.get("WT_TEST_SMALL"):      # test hook: small rankers for code tests on synthetic data
        CFG.update(trees=40, ranker_queries=3000, conf_queries=5000, valid_sub=400, test_sub=300, cert_n=40)
    DATASETS = ["GDELT", "ICEWS18", "YAGO", "ICEWS14", "ICEWS05-15", "WIKI"]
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
''', '''@app.cell
def _(CFG, DATA, DATASETS, N_JOBS, STORE, gc, resource, wt):
    # ---- PHASE A: in-domain rankers of every dataset (the sources come first) ---------------------------------------
    A_ALL = {}
    for _ds in DATASETS:
        A_ALL[_ds] = wt.phase_a(DATA[_ds], STORE, CFG, N_JOBS)
        STORE.put("logs/run.log")
        gc.collect()
    wt.log(f"phase A complete; peak RAM so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    return (A_ALL,)
''', '''@app.cell
def _(A_ALL, CFG, DATA, N_JOBS, STORE, gc, resource, time, wt):
    # ---- PHASE B: every test question scored by its own and every source's rankers ------------------------------------
    B_ALL = {}
    for _ds in ["ICEWS14", "YAGO", "WIKI", "ICEWS05-15", "ICEWS18", "GDELT"]:
        _t0 = time.time()
        B_ALL[_ds] = wt.phase_b(DATA[_ds], STORE, CFG, A_ALL, N_JOBS)
        _m = {k: 100 * float(v.mean()) for k, v in B_ALL[_ds]["rr"].items() if k.endswith("uf_names")}
        wt.log(f"{_ds}: " + ", ".join(f"{k} {v:.2f}" for k, v in _m.items()) +
               f"; peak RAM so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
        STORE.put("logs/run.log")
        gc.collect()
    return (B_ALL,)
''', '''@app.cell
def _(A_ALL, B_ALL, STORE, mo, os, wt, zipfile):
    # ---- ANALYSIS, REPORT and ZIP -------------------------------------------------------------------------------------
    R = wt.analyse(B_ALL, A_ALL)
    STORE.save_json("results/summary.json", R)
    REPORT = wt.report(R)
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
    if "witness_transfer/exports/witness_transfer_results.zip" not in STORE.listing("witness_transfer/exports"):
        raise RuntimeError("the results zip was written locally but is not listed in the bucket after upload")
    wt.log("report and zip uploaded: witness_transfer/reports/REPORT.md, witness_transfer/exports/witness_transfer_results.zip")
    with open(_z, "rb") as _f:
        _dl = mo.download(_f.read(), filename="witness_transfer_results.zip", label="Download the results zip")
    mo.vstack([_dl, mo.md(REPORT)])
    return
''']

HEAD = '''# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "lightgbm>=4.0",
#     "huggingface_hub>=1.5",
# ]
# ///
# Witness transfer (CPU): one ranker trained on GDELT / ICEWS18 / YAGO, applied unchanged to every other graph.
# No buttons, no time limit, no retries. Every result goes to the Hugging Face bucket.

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

'''
TAIL = '''

if __name__ == "__main__":
    app.run()
'''
src = (HEAD + "\n\n".join(CELLS) + TAIL).replace("__TIMING__", TIMING)
with open(os.path.join(NB_DIR, "witness_transfer_molab.py"), "w") as f:
    f.write(src.replace("__TOKEN__", TOKEN))
print("built", len(src.splitlines()), "lines")
