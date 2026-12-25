"""Builds notebooks/reciprocal_bayes_molab.py ."""
import re, os

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = "notebooks"
WPL = open(os.path.join(HERE, "wp_lib.py")).read()
RBL = open(os.path.join(HERE, "rb_lib.py")).read()
assert "'''" not in WPL and "'''" not in RBL
TOKEN = ""

INTRO = r'''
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
    import scipy, numpy as np
    import marimo as mo
    WORK = os.path.abspath(os.environ.get("RB_WORK", "rb_work"))
    os.makedirs(WORK, exist_ok=True)
    print(f"work folder {WORK}; numpy {np.__version__}, scipy {scipy.__version__}", flush=True)
    return WORK, gc, importlib, json, mo, np, os, resource, sys, time, zipfile
''', f"""@app.cell
def _(WORK, importlib, os, sys):
    # ---- LIBRARIES (the same files as experiments/witness_process/wp_lib.py and rb_lib.py) ----------------------------------------
    WP_SRC = r'''{WPL}'''
    RB_SRC = r'''{RBL}'''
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
    print(f"libraries loaded: wp_lib {{len(WP_SRC.splitlines())}} lines, rb_lib {{len(RB_SRC.splitlines())}} lines", flush=True)
    return rb, wp
""", '''@app.cell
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
''', '''@app.cell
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
''', '''@app.cell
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
''', '''@app.cell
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
''']

HEAD = '''# /// script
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

'''
TAIL = '''

if __name__ == "__main__":
    app.run()
'''
src = HEAD + "\n\n".join(CELLS) + TAIL
with open(os.path.join(NB_DIR, "reciprocal_bayes_molab.py"), "w") as f:
    f.write(src.replace("__TOKEN__", TOKEN))
print("built", len(src.splitlines()), "lines")
