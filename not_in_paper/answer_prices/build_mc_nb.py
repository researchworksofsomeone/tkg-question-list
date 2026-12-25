"""Builds not_in_paper/notebooks/market_clearing_molab.py ."""
import re, os

HERE = os.path.dirname(os.path.abspath(__file__))
WEL = "experiments/witness_process"
NB_DIR = "not_in_paper/notebooks"
WPL = open(os.path.join(WEL, "wp_lib.py")).read()
RBL = open(os.path.join(HERE, "mc_lib.py")).read()
assert "'''" not in WPL and "'''" not in RBL
TIMING = "Timing to be measured."
TOKEN = ""

INTRO = r'''
    # Market-clearing answer prices (CPU, 5 datasets)

    **Idea.** On each test day, every question is a buyer that takes exactly one answer, and every entity is a
    seller. An entity's supply is how often it is expected to be an answer that day, estimated **from history only**
    (decayed participation before the day). Ranking each question on its own ignores supply: a popular entity gets
    "sold" to far more questions than it can serve. An entropic, unbalanced optimal-transport plan between the day's
    questions and the entities clears this market (Sinkhorn scaling, as in economics' price adjustment). Its dual
    variable is a per-day **price** for each entity. The new score of candidate e for question q is
    τ·z(q, e) + log v(e). With the market switched off (ρ = 0), the ensemble is recovered exactly.

    **What runs** (ICEWS14, ICEWS18, ICEWS05-15, YAGO, WIKI; GDELT has no candidate dumps):
    - V0: the 4-seed closure-learner ensemble.
    - M_hist: the market with history supply.
    - M_flat: flat supply (a pure hubness correction, the analogue of inverted softmax in retrieval).
    - M_hist_lag: strictly online. Prices are cleared on day t−1's questions and applied to day t, so the day's own
      question set is never used.

    Every parameter (temperature, market strength ρ, supply half-life, smoothing) is fitted on **valid**. Test is
    scored once, with a paired bootstrap against V0.

    **Pre-registered kill test** (run log #130): M_hist − V0 ≥ +0.3 MRR with p < 0.01 on at least 3 of 5
    datasets, and the online lag variant must keep at least half of that gain.

    **Compute.** CPU only. TIMING_LINE

    No buttons and no retries. Each dataset's result is uploaded when it finishes, and a restart skips finished
    datasets.

    **Results.** `hf://buckets/<bucket>/market_clearing/`:
    - `results/<dataset>.json`
    - `reports/REPORT.md`
    - `exports/market_clearing_results.zip`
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
    WORK = os.path.abspath(os.environ.get("MC_WORK", "mc_work"))
    os.makedirs(WORK, exist_ok=True)
    print(f"work folder {WORK}; numpy {np.__version__}, scipy {scipy.__version__}", flush=True)
    return WORK, gc, importlib, json, mo, np, os, resource, sys, time, zipfile
''', f"""@app.cell
def _(WORK, importlib, os, sys):
    # ---- LIBRARIES (the same files as experiments/witness_process/wp_lib.py and not_in_paper/answer_prices/mc_lib.py) ----------------
    WP_SRC = r'''{WPL}'''
    RB_SRC = r'''{RBL}'''
    _dir = os.path.join(WORK, "code")
    os.makedirs(_dir, exist_ok=True)
    for _name, _src in (("wp_lib", WP_SRC), ("mc_lib", RB_SRC)):
        with open(os.path.join(_dir, _name + ".py"), "w") as _f:
            _f.write(_src)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    for _name in ("mc_lib", "wp_lib"):
        sys.modules.pop(_name, None)
    wp = importlib.import_module("wp_lib")
    mc = importlib.import_module("mc_lib")
    print(f"libraries loaded: wp_lib {{len(WP_SRC.splitlines())}} lines, mc_lib {{len(RB_SRC.splitlines())}} lines", flush=True)
    return mc, wp
""", '''@app.cell
def _(WORK, os, wp):
    # ---- BUCKET: set HF_BUCKET and HF_TOKEN, or the *_LOCAL_BUCKET folder below. ---------------
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _local = os.environ.get("MC_LOCAL_BUCKET")   # a folder to use instead of a bucket
    STORE = wp.Store(WORK, os.environ["HF_BUCKET"], os.environ["HF_TOKEN"], "market_clearing",
                     local_dir=os.path.abspath(_local) if _local else None)
    wp.set_logfile(STORE.lpath("logs/run.log"))
    STORE.probe()
    wp.log(f"bucket {'(local test folder)' if _local else os.environ['HF_BUCKET']}/market_clearing: write, list and delete OK")
    return (STORE,)
''', '''@app.cell
def _(STORE, WORK, os, wp):
    # ---- DATA AND PREFLIGHT ------------------------------------------------------------------------------------------
    CFG = dict()
    DATASETS = [d for d in os.environ.get("MC_DATASETS", "ICEWS14,YAGO,ICEWS05-15,WIKI,ICEWS18").split(",") if d]
    RAW = wp.fetch_data(os.path.join(WORK, "data"))
    _min = int(os.environ.get("MC_MIN_DUMP_BYTES", 10_000_000))
    _have = {}
    for _folder in sorted({_p.rsplit("/", 1)[0] for _d in DATASETS for _p in wp.DUMPS[_d]}):
        _have.update(STORE.listing(_folder))
    for _ds in DATASETS:
        if not wp.DUMPS.get(_ds):
            raise ValueError(f"{_ds}: no ensemble candidate dumps exist for this dataset")
        for _p in wp.DUMPS[_ds]:
            if _have.get(_p, 0) < _min:
                raise FileNotFoundError(f"{_ds}: the ensemble dump {_p} is missing from the bucket (or smaller than expected)")
    wp.log(f"preflight OK: data for {DATASETS}; all ensemble dumps present")
    return CFG, DATASETS, RAW
''', '''@app.cell
def _(CFG, DATASETS, RAW, STORE, WORK, gc, json, mc, os, resource, time, wp):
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
        RESULTS[_ds] = mc.run_dataset(wp.load_dataset(RAW, _ds), STORE, os.path.join(WORK, "cache"))
        _m = RESULTS[_ds]["test_MRR"]
        wp.log(f"{_ds}: done in {(time.time() - _t0) / 60:.1f} min; test MRR V0 {_m['V0']:.2f}, "
               f"M_hist {_m['M_hist']:.2f}, M_hist_lag {_m['M_hist_lag']:.2f}; "
               f"peak RAM so far {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
        STORE.put("logs/run.log")
        gc.collect()
    return (RESULTS,)
''', '''@app.cell
def _(RESULTS, STORE, mc, mo, os, wp, zipfile):
    # ---- REPORT and ZIP ----------------------------------------------------------------------------------------------------
    REPORT = mc.report(RESULTS)
    _p = STORE.lpath("reports/REPORT.md")
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(REPORT)
    STORE.put("reports/REPORT.md")
    STORE.put("logs/run.log")
    _z = STORE.lpath("exports/market_clearing_results.zip")
    os.makedirs(os.path.dirname(_z), exist_ok=True)
    _root = STORE.lpath("")
    with zipfile.ZipFile(_z, "w", zipfile.ZIP_DEFLATED) as _zf:
        for _sub in ("results", "reports", "logs"):
            for _dp, _, _fs in os.walk(os.path.join(_root, _sub)):
                for _fn in _fs:
                    _zf.write(os.path.join(_dp, _fn), os.path.relpath(os.path.join(_dp, _fn), _root))
    STORE.put("exports/market_clearing_results.zip")
    if "market_clearing/exports/market_clearing_results.zip" not in STORE.listing("market_clearing/exports"):
        raise RuntimeError("the results zip was written locally but is not listed in the bucket after upload")
    wp.log("report and zip uploaded: market_clearing/reports/REPORT.md, market_clearing/exports/market_clearing_results.zip")
    with open(_z, "rb") as _f:
        _dl = mo.download(_f.read(), filename="market_clearing_results.zip", label="Download the results zip")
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
# Market-clearing answer prices (CPU): does a per-day entity price from history supply add to the 4-seed ensemble? No buttons, no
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
with open(os.path.join(NB_DIR, "market_clearing_molab.py"), "w") as f:
    f.write(src.replace("__TOKEN__", TOKEN).replace("TIMING_LINE", TIMING))
print("built", len(src.splitlines()), "lines")
