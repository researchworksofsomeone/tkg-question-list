"""Builds the molab notebook witness_process_molab.py from wp_lib.py. Output: notebooks/witness_process_molab.py."""
import re, os

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = "notebooks"
LIB = open(os.path.join(HERE, "wp_lib.py")).read()
assert "'''" not in LIB
TOKEN = ""

INTRO = r'''
    # Witness process: one generative law behind the witness levels (CPU screening, 6 datasets)

    **Why.** Our witness levels (W3 triple seen, W2 pair seen, W1 two hops, W0 seen elsewhere, Wn never seen) and
    the age law were measured on test. This notebook tests whether ONE fitted process, a hierarchical,
    recency-discounted Pitman-Yor ladder (the Bayesian model behind Kneser-Ney smoothing, here with relational
    contexts), predicts them from training history alone. It also checks whether the process adds to our 4-seed
    ensemble.

    **The process.** It backs off along stream (s,r) -> subject s -> two hops -> relation r (continuation counts) ->
    uniform:
    P_k(o) = [max(c_k(o) - d_k, 0) + (theta_k + D_k) P_{k-1}(o)] / (theta_k + C_k).
    The first two levels use decayed counts, sum of (t - tau)^-gamma. The 9 parameters are fitted by prequential
    likelihood on the second half of TRAIN only.

    **What is measured on test** (all predictions come before any test answer is looked at):
    - E1: share of questions per witness level, predicted vs actual, plus a reliability slope.
    - E2: per-level MRR and overall MRR predicted by self-simulation vs actual.
    - E3: Law R slope (RR points lost per doubling of witness age), predicted vs actual.
    - E4: the process alone, as a forecaster.
    - E5: ensemble + process. The fusion weights are chosen on VALID; test is scored once; a paired bootstrap gives
      the p-value.

    The pre-registered kill criteria are printed at the end (run log #124).

    **Data.** The RE-GCN splits, downloaded from GitHub. The 4-seed candidate dumps already in the bucket
    (closure_experts/, closure_ensemble/, closure_ensemble_yw/) are read for E5. GDELT has no dumps, so it runs
    E1 to E4 only.

    **Compute.** CPU only. Peak RAM is estimated under 10 GB (ICEWS18: four dumps of 0.55 GB each). Run time was
    measured on synthetic data of the real sizes:
    - ICEWS18 size: fit 4.5 min, then 3.3 ms per question, about 25 min in all with the dumps.
    - GDELT size: fit about 12 min, then 2.9 ms per question (610k questions), about 45 min.
    - All six datasets: about 2.5 h.

    No buttons and no time limit. Every chunk of results is uploaded at once, and a restart continues from the last
    uploaded chunk with identical numbers (seeded per time step). No retries: any failure stops with the full error.

    **Results.** `hf://buckets/<bucket>/witness_process/`:
    - `results/<dataset>.json`
    - `reports/REPORT.md`
    - `exports/witness_process_results.zip`
    - `arrays/`, `state/`, `logs/`
'''

CELLS = []
CELLS.append(f'''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""{INTRO}    """)
    return
''')
CELLS.append('''@app.cell
def _():
    # ---- SETUP -----------------------------------------------------------------------------------------------
    import os, sys, subprocess, importlib, gc, json, time, zipfile, resource
    try:
        import huggingface_hub as _hh
        _v = tuple(int(x) for x in _hh.__version__.split(".")[:2])
        if _v < (1, 5):
            raise ImportError(_hh.__version__)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub>=1.5"], check=True)
    import scipy, numpy as np
    import marimo as mo
    WORK = os.path.abspath(os.environ.get("WP_WORK", "wp_work"))
    os.makedirs(WORK, exist_ok=True)
    print(f"work folder {WORK}; numpy {np.__version__}, scipy {scipy.__version__}", flush=True)
    return WORK, gc, importlib, json, mo, np, os, resource, sys, time, zipfile
''')
CELLS.append(f"""@app.cell
def _(WORK, importlib, os, sys):
    # ---- LIBRARY (the same file as experiments/witness_process/wp_lib.py) -----------------------------------------------------
    LIB_SRC = r'''{LIB}'''
    _path = os.path.join(WORK, "code", "wp_lib.py")
    os.makedirs(os.path.dirname(_path), exist_ok=True)
    with open(_path, "w") as _f:
        _f.write(LIB_SRC)
    _spec = importlib.util.spec_from_file_location("wp_lib", _path)
    wp = importlib.util.module_from_spec(_spec)
    sys.modules["wp_lib"] = wp
    _spec.loader.exec_module(wp)
    print(f"witness-process library loaded: {{len(LIB_SRC.splitlines())}} lines", flush=True)
    return (wp,)
""")
CELLS.append('''@app.cell
def _(WORK, os, wp):
    # ---- BUCKET: set HF_BUCKET and HF_TOKEN, or the *_LOCAL_BUCKET folder below. ---------------
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _local = os.environ.get("WP_LOCAL_BUCKET")   # a folder to use instead of a bucket
    STORE = wp.Store(WORK, os.environ["HF_BUCKET"], os.environ["HF_TOKEN"], "witness_process",
                     local_dir=os.path.abspath(_local) if _local else None)
    wp.set_logfile(STORE.lpath("logs/run.log"))
    STORE.probe()
    wp.log(f"bucket {'(local test folder)' if _local else os.environ['HF_BUCKET']}/witness_process: write, list and delete OK")
    return (STORE,)
''')
CELLS.append('''@app.cell
def _(STORE, WORK, os, wp):
    # ---- DATA AND PREFLIGHT ------------------------------------------------------------------------------------------
    CFG = dict(seed=0, fit_times=60, fit_queries=30000, n_sim=16, chunk_times=3, fusion=True)
    DATASETS = [d for d in os.environ.get("WP_DATASETS", "ICEWS14,YAGO,ICEWS05-15,WIKI,ICEWS18,GDELT").split(",") if d]
    RAW = wp.fetch_data(os.path.join(WORK, "data"))
    _min = int(os.environ.get("WP_MIN_DUMP_BYTES", 10_000_000))   # real dumps are 65-550 MB; the test hook lowers this
    _have = {}
    for _folder in sorted({_p.rsplit("/", 1)[0] for _d in DATASETS for _p in wp.DUMPS.get(_d, [])}):
        _have.update(STORE.listing(_folder))
    for _ds in DATASETS:
        if _ds not in wp.DATASETS:
            raise ValueError(f"unknown dataset {_ds}")
        for _p in wp.DUMPS[_ds]:
            if _have.get(_p, 0) < _min:
                raise FileNotFoundError(f"{_ds}: the ensemble dump {_p} is missing from the bucket (or smaller than expected)")
    wp.log(f"preflight OK: data for {DATASETS}; all {sum(len(wp.DUMPS[d]) for d in DATASETS)} ensemble dumps present")
    return CFG, DATASETS, RAW
''')
CELLS.append('''@app.cell
def _(CFG, DATASETS, RAW, STORE, WORK, gc, json, os, resource, time, wp):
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
        _D = wp.load_dataset(RAW, _ds)
        _cfg = dict(CFG, fusion=bool(wp.DUMPS[_ds]))
        RESULTS[_ds] = wp.run_dataset(_D, STORE, _cfg, os.path.join(WORK, "cache"))
        wp.log(f"{_ds}: done in {(time.time() - _t0) / 60:.1f} min; WP alone test MRR {100 * RESULTS[_ds]['E4_WP_test_MRR']:.2f}; "
               f"peak RAM so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
        STORE.put("logs/run.log")
        del _D
        gc.collect()
    return (RESULTS,)
''')
CELLS.append('''@app.cell
def _(RESULTS, STORE, mo, os, wp, zipfile):
    # ---- REPORT and ZIP ----------------------------------------------------------------------------------------------------
    REPORT = wp.report(RESULTS)
    _p = STORE.lpath("reports/REPORT.md")
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(REPORT)
    STORE.put("reports/REPORT.md")
    STORE.put("logs/run.log")
    _z = STORE.lpath("exports/witness_process_results.zip")
    os.makedirs(os.path.dirname(_z), exist_ok=True)
    _root = STORE.lpath("")
    with zipfile.ZipFile(_z, "w", zipfile.ZIP_DEFLATED) as _zf:
        for _sub in ("results", "reports", "state", "logs"):
            for _dp, _, _fs in os.walk(os.path.join(_root, _sub)):
                for _fn in _fs:
                    _zf.write(os.path.join(_dp, _fn), os.path.relpath(os.path.join(_dp, _fn), _root))
    STORE.put("exports/witness_process_results.zip")
    if "witness_process/exports/witness_process_results.zip" not in STORE.listing("witness_process/exports"):
        raise RuntimeError("the results zip was written locally but is not listed in the bucket after upload")
    wp.log(f"report and zip uploaded: witness_process/reports/REPORT.md, witness_process/exports/witness_process_results.zip")
    with open(_z, "rb") as _f:
        _dl = mo.download(_f.read(), filename="witness_process_results.zip", label="Download the results zip")
    mo.vstack([_dl, mo.md(REPORT)])
    return
''')

HEAD = '''# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "huggingface_hub>=1.5",
# ]
# ///
# Witness process screening (CPU): does one fitted generative process predict the witness-level laws, and does it add
# to the 4-seed ensemble? No buttons, no time limit, no retries. Every result goes to the Hugging Face bucket.

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

'''
TAIL = '''

if __name__ == "__main__":
    app.run()
'''
src = HEAD + "\n\n".join(CELLS) + TAIL
with open(os.path.join(NB_DIR, "witness_process_molab.py"), "w") as f:
    f.write(src.replace("__TOKEN__", TOKEN))
print("built", len(src.splitlines()), "lines")
