"""Builds notebooks/bestofk_{freqdiff,nadex}_molab.py .
The event library (FreqDiff/NADEx runners, data hooks, bucket store) is copied verbatim from the consolidated
notebook's LIB_SRC, i.e. the code that trained the checkpoints being audited."""
import re, os

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = "notebooks"
FULL = open(os.path.join("not_in_paper/notebooks", "icml2027_full_molab.py")).read()
_a = FULL.index("    LIB_SRC = r'''\n") + len("    LIB_SRC = r'''\n")
_b = FULL.index("\n'''\n", _a)
EVL = FULL[_a:_b] + "\n"
AUL = open(os.path.join(HERE, "audit_lib.py")).read()
assert "'''" not in EVL and "'''" not in AUL
TOKEN = ""

TIMES = {
    "freqdiff": ("16 checkpoints: seeds 2026, 1, 2, 3 on ICEWS14, ICEWS05-15, ICEWS18 and GDELT",
                 "Measured on molab (our logs, one sample, valid + test): FreqDiff GDELT 2.5 min; NADEx, which uses "
                 "the same backbone, 0.1 / 0.9 / 2.9 min on ICEWS14 / ICEWS05-15 / ICEWS18. Here only test runs, "
                 "with 20 samples: the GPU part is done 20 times and the data part once. Estimate from those "
                 "measurements: about 5-20 min per checkpoint, 3-5 h in total. "
                 "The log prints the time per checkpoint and an estimate of what is left after every tenth of a "
                 "checkpoint."),
    "nadex": ("9 checkpoints: seeds 1, 2, 3 on ICEWS14, ICEWS05-15, ICEWS18 (tested with the README flags)",
              "The released one-sample test pass of these checkpoints took (molab GPU, our logs, valid + test): "
              "ICEWS14 0.1 min, ICEWS05-15 0.9 min, ICEWS18 2.9 min. With 20 samples the GPU part is done 20 times "
              "and the data part once, so expect roughly 1-3 min (ICEWS14), 5-15 min (ICEWS05-15) and 15-40 min "
              "(ICEWS18) per checkpoint, about 1.5-3 h in total. The log prints the time per checkpoint and an "
              "estimate of what is left."),
}
NAME = {"freqdiff": "FreqDiff (EMNLP 2026, commit 0f63433)", "nadex": "NADEx (Findings of EACL 2026, commit 0b19020)"}


def intro(model):
    what, time_txt = TIMES[model]
    return rf'''
    # Best-of-K audit of {NAME[model]} (GPU)

    **Why.** Our reruns of the released code with the authors' settings miss the published numbers (FreqDiff:
    44.0 / 33.0 / 48.3 / 22.9 vs 50.9 / 36.9 / 54.7 / 25.0 on ICEWS14 / ICEWS18 / ICEWS05-15 / GDELT; NADEx:
    38.4 / 28.2 / 41.2 vs 49.0 / 36.8 / 52.2). The released `utils_entity.py` contains `get_total_rank_multi`: it
    ranks K diffusion samples of the same test day and keeps the sample with the highest **test** MRR. The same code
    sits commented out inside their `get_total_rank`. The released `main.py` draws one sample, so the function is
    never called. This notebook measures what that selection rule would report.

    **What runs.** {what}. Each trained best-validation checkpoint (already in the bucket) is tested once with the
    authors' own `--test` path, patched in two lines: 20 diffusion samples per test day instead of 1, and every
    sample's filtered and raw rank of every question recorded. No training, and no setting is changed.

    **What is computed** (after the run, from the recorded ranks):
    - single-sample MRR (what the released code reports);
    - their selection rule for K = 1, 2, 3, 5, 10, 20 (expected value over random K-subsets of the 20 samples);
    - the K-sample ensemble (mean of K score vectors, which uses no label);
    - an order-statistics law that predicts the gain from the day-level spread, and the K it needs to reach the
      published number.

    Their own `get_total_rank_multi` is run on every tenth test day and must give the same value as the replay.

    **Pre-registered verdict** (run log #128). Selection on test explains the gap if best-of-20 closes at least
    half of it on at least 2 of 3 ICEWS sets. It does not explain it if it closes less than a quarter on all three.

    **Time.** {time_txt}

    No buttons and no retries. Every checkpoint's arrays go to the bucket as soon as they are done, and a restart
    skips finished checkpoints. A checkpoint in progress saves its days and random state every 10 minutes and
    continues exactly from there.

    **Results** in `hf://buckets/<bucket>/bestofk_audit/`:
    - `arrays/<unit>.npz`
    - `results/{model}.json`
    - `reports/REPORT_{model}.md`
    - `exports/bestofk_{model}_results.zip`
'''


def cells(model):
    return [f'''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""{intro(model)}    """)
    return
''', '''@app.cell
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
''', f"""@app.cell
def _(WORK, importlib, os, sys):
    # ---- LIBRARIES: the event library that trained the checkpoints (verbatim) and the audit library ----------------------
    EV_SRC = r'''{EVL}'''
    AU_SRC = r'''{AUL}'''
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
    print(f"libraries loaded: ev_lib {{len(EV_SRC.splitlines())}} lines, audit_lib {{len(AU_SRC.splitlines())}} lines", flush=True)
    return au, ev
""", f'''@app.cell
def _(HOST, WORK, au, ev, os):
    # ---- BUCKET: set HF_BUCKET and HF_TOKEN, or the *_LOCAL_BUCKET folder below. ---------------
    MODEL = "{model}"
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _local = os.environ.get("AUD_LOCAL_BUCKET")   # a folder to use instead of a bucket
    _ld = os.path.abspath(_local) if _local else None
    HF_BUCKET, HF_TOKEN, _src = ev.find_credentials(WORK, os.getcwd())
    STORE = ev.Store(os.path.join(WORK, "store"), HF_BUCKET, HF_TOKEN, prefix="bestofk_audit", local_dir=_ld)
    LOG_REL = f"logs/{{MODEL}}_{{HOST}}.log"
    ev.set_logfile(STORE._lpath(LOG_REL))
    _ok, _msg = STORE.probe(HOST)
    ev.log(f"bucket {{'(local test folder)' if _local else HF_BUCKET}}/bestofk_audit: {{'OK' if _ok else 'FAILED'}} - {{_msg}}")
    if not _ok:
        raise RuntimeError("The Hugging Face bucket is not writable, so results would be lost. " + _msg)
    READ = {{}}   # one read-only view per folder that holds trained checkpoints
    for _u in au.UNITS[MODEL]:
        _top = _u["rel"].split("/", 1)[0]
        if _top not in READ:
            READ[_top] = ev.Store(os.path.join(WORK, "ckread", _top), HF_BUCKET, HF_TOKEN, prefix=_top, local_dir=_ld)
    return LOG_REL, MODEL, READ, STORE
''', '''@app.cell
def _(MODEL, READ, STORE, WORK, au, ev, os):
    # ---- PREFLIGHT: every checkpoint present, code fetched, patch sites found, data prepared --------------------------------
    _only = [x for x in os.environ.get("AUD_UNITS", "").split(",") if x]   # offline test hook only
    UNITS = [u for u in au.UNITS[MODEL] if not _only or u["name"] in _only]
    if os.environ.get("AUD_K"):                                             # offline test hook only
        au.K_MAX = int(os.environ["AUD_K"]); au.K_LIST = tuple(k for k in au.K_LIST if k <= au.K_MAX) + (
            (au.K_MAX,) if au.K_MAX not in au.K_LIST else ())
    if os.environ.get("AUD_CHECK_EVERY"):                                   # offline test hook only
        au.CHECK_EVERY = int(os.environ["AUD_CHECK_EVERY"])
    _miss = []
    for _u in UNITS:
        _top, _rest = _u["rel"].split("/", 1)
        if _rest not in READ[_top].list(_rest.rsplit("/", 1)[0] + "/"):
            _miss.append(_u["rel"])
    if _miss:
        raise FileNotFoundError(f"trained checkpoints missing from the bucket: {_miss}")
    _repo_env = os.environ.get("AUD_FD_REPO" if MODEL == "freqdiff" else "AUD_NADEX_REPO")   # offline test hook only
    if _repo_env:
        REPO = os.path.abspath(_repo_env)
    else:
        REPO = ev.fetch_freqdiff(WORK, ev.log) if MODEL == "freqdiff" else ev.fetch_nadex(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    au.check_patches(ev, REPO, MODEL)
    for _ds in sorted({_u["ds"] for _u in UNITS}):
        if MODEL == "freqdiff":
            ev._prepare_data(REPO, _ds, ev.log)
        else:
            ev._prepare_nadex_data(REPO, ev.NADEX_NAME[_ds], ev.log)
    ev.log(f"preflight OK: {len(UNITS)} trained {MODEL} checkpoints in the bucket, code at {REPO}, patch sites found, "
           f"data ready; K = {au.K_MAX} samples per test day")
    return REPO, SHIMS, UNITS
''', '''@app.cell
def _(LOG_REL, MODEL, READ, REPO, SHIMS, STORE, UNITS, au, ev, np, os, pickle, time, torch):
    # ---- RUN: one checkpoint at a time; finished ones are read back from the bucket -------------------------------------
    RESULTS = {}

    def _load_npz(rel):
        STORE.get(rel)
        with np.load(STORE._lpath(rel)) as _z:
            return {k: _z[k] for k in _z.files}

    _done = set(STORE.list("arrays/"))
    for _u in UNITS:
        _rel = f"arrays/{_u['name']}.npz"
        if _rel in _done:
            ev.log(f"{_u['name']}: finished earlier, read from the bucket")
        else:
            _top, _rest = _u["rel"].split("/", 1)
            if not READ[_top].get(_rest):
                raise FileNotFoundError(f"{_u['rel']}: download failed")
            _prel = f"ckpt/{_u['name']}_partial.pkl"
            _partial = None
            if STORE.get(_prel):
                with open(STORE._lpath(_prel), "rb") as _f:
                    _partial = pickle.load(_f)
                ev.log(f"{_u['name']}: continuing after {len(_partial['days'])} finished test days")

            def _save_partial(obj, _prel=_prel):
                _p = STORE._lpath(_prel)
                os.makedirs(os.path.dirname(_p), exist_ok=True)
                with open(_p + ".tmp", "wb") as _f:
                    pickle.dump(obj, _f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(_p + ".tmp", _p)
                if not STORE.put(_prel):
                    raise RuntimeError(f"upload of {_prel} failed")
            ev.log(f"{_u['name']}: start (checkpoint {_u['rel']})")
            _t0 = time.time()
            _arr = au.run_unit(_u, ev, REPO, SHIMS, READ[_top]._lpath(_rest), ev.log, K=au.K_MAX,
                               partial=_partial, save_partial=_save_partial,
                               every_min=float(os.environ.get("AUD_PARTIAL_MIN", "10")))   # env: offline test hook only
            _p = STORE._lpath(_rel)
            os.makedirs(os.path.dirname(_p), exist_ok=True)
            np.savez_compressed(_p + ".tmp.npz", **_arr)
            os.replace(_p + ".tmp.npz", _p)
            if not STORE.put(_rel):
                raise RuntimeError(f"upload of {_rel} failed")
            if _partial is not None or os.path.exists(STORE._lpath(_prel)):
                STORE.delete(_prel)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            ev.log(f"{_u['name']}: saved {_rel} ({(time.time() - _t0) / 60:.1f} min)")
        RESULTS[_u["name"]] = au.analyse_unit(_load_npz(_rel), _u["model"], _u["ds"], _u["seed"])
        _r = RESULTS[_u["name"]]
        ev.log(f"    single {_r['single_mean']:.2f}; best-of-{au.K_MAX} {_r['best_of_k'][str(au.K_MAX)]:.2f}; "
               f"ensemble {max(_r['ensemble'].items(), key=lambda kv: int(kv[0]))[1] if _r['ensemble'] else float('nan'):.2f}; "
               f"paper {_r.get('paper', '-')}")
        STORE.write_json(f"results/{MODEL}_units.json", RESULTS)
        STORE.put(LOG_REL)
    return (RESULTS,)
''', '''@app.cell
def _(LOG_REL, MODEL, RESULTS, STORE, au, ev, mo, os, zipfile):
    # ---- REPORT and ZIP ----------------------------------------------------------------------------------------------------
    SUMMARY, VERDICT = au.summarise(RESULTS)
    STORE.write_json(f"results/{MODEL}.json", dict(units=RESULTS, groups=SUMMARY, verdict=VERDICT, K=au.K_MAX))
    REPORT = au.report(RESULTS, SUMMARY, VERDICT, au.K_MAX)
    _rr = f"reports/REPORT_{MODEL}.md"
    _p = STORE._lpath(_rr)
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(REPORT)
    if not STORE.put(_rr):
        raise RuntimeError(f"upload of {_rr} failed")
    STORE.put(LOG_REL)
    _zr = f"exports/bestofk_{MODEL}_results.zip"
    _z = STORE._lpath(_zr)
    os.makedirs(os.path.dirname(_z), exist_ok=True)
    _root = STORE._lpath("")
    with zipfile.ZipFile(_z, "w", zipfile.ZIP_DEFLATED) as _zf:
        for _sub in ("results", "reports", "logs"):
            for _dp, _, _fs in os.walk(os.path.join(_root, _sub)):
                for _fn in _fs:
                    if _sub == "results" and not _fn.startswith(MODEL):
                        continue
                    _zf.write(os.path.join(_dp, _fn), os.path.relpath(os.path.join(_dp, _fn), _root))
    if not STORE.put(_zr):
        raise RuntimeError(f"upload of {_zr} failed")
    if _zr not in STORE.list("exports/"):
        raise RuntimeError("the results zip was written locally but is not listed in the bucket after upload")
    ev.log(f"report and zip uploaded: bestofk_audit/{_rr}, bestofk_audit/{_zr}")
    with open(_z, "rb") as _f:
        _dl = mo.download(_f.read(), filename=f"bestofk_{MODEL}_results.zip", label="Download the results zip")
    mo.vstack([_dl, mo.md(REPORT)])
    return
''']


HEAD = '''# /// script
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
# Best-of-K audit (GPU): what the authors' unused test-time selection rule would report. No buttons, no time limit, no
# retries. Every result goes to the Hugging Face bucket.

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

'''
TAIL = '''

if __name__ == "__main__":
    app.run()
'''
for model in ("freqdiff", "nadex"):
    src = HEAD + "\n\n".join(cells(model)) + TAIL
    with open(os.path.join(NB_DIR, f"bestofk_{model}_molab.py"), "w") as f:
        f.write(src.replace("__TOKEN__", TOKEN))
    print("built", model, len(src.splitlines()), "lines")
