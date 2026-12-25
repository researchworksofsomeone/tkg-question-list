"""Assembles closure_experts_molab.py: the closure learner (cross-fitted) + FreqDiff (authors' code, resumable) + the
expert arbiter, on ICEWS14 / ICEWS18 / ICEWS05-15."""
import os, sys, re

HERE = os.path.dirname(os.path.abspath(__file__))
SCR = os.path.dirname(HERE)
OUT = sys.argv[1]
ev3 = open(os.path.join(SCR, "lib_events.py")).read().replace('os.environ.get("DUMP_CAND")', "DUMP_CANDIDATES")
ev3 = "DUMP_CANDIDATES = True   # the expert arbiter needs every valid/test question's candidates and scores\n\n" + ev3
parts = [open(os.path.join(SCR, "..", "not_in_paper", "notebooks", "chess_src", "lib_core.py")).read(), ev3, open(os.path.join(SCR, "lib_regcn.py")).read(),
         open(os.path.join(HERE, "lib_fd.py")).read(), open(os.path.join(HERE, "lib_blend.py")).read()]
lib = "\n\n\n".join(p.rstrip() for p in parts) + "\n"
assert "'''" not in lib
# the bucket credentials lines are copied from the event-notebook builder (read from the environment)
cred = [l for l in open(os.path.join(SCR, "build_events_nb.py")).read().splitlines()
        if l.strip().startswith(('os.environ["HF_BUCKET"]', 'os.environ["HF_TOKEN"]'))]
assert len(cred) == 2

NB = r'''# /// script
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
# Expert arbiter for event forecasting: our closure learner and FreqDiff (the 2026 state of the art) as two experts,
# arbitrated per question. One notebook, no buttons, no time limit. Every result goes to the Hugging Face bucket.

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Expert arbiter: closure cells + FreqDiff, on ICEWS14, ICEWS18, ICEWS05-15

    **Why this notebook.** On the three ICEWS benchmarks our closure learner trails FreqDiff (EMNLP 2026). The theory
    (research notebook #64) proves two blind spots of FreqDiff: it reads only the subject's last 64 events, and its
    input never encodes the query time. Our cells see both. This notebook tests whether an arbiter that uses
    *both* experts, and learns per question whom to trust, beats both.

    **What runs, per dataset (each step is skipped if its result is already in the bucket):**
    1. *Closure learner, cross-fitted.* The arbiter learns from about 90k training questions. Before each of 4 time
       blocks, the neural cells are retrained on everything before the block, so no question sees a model that has
       memorised its answer. It saves every valid/test question's candidates and scores.
    2. *FreqDiff, the authors' code* (github.com/AONE-NLP/FreqDiff, pinned commit), with their default settings, best
       epoch chosen on valid, and early stopping. Training checkpoints go to the bucket every 10 minutes (model,
       optimiser, schedule, position in the epoch, every random state), so a crash resumes exactly. It dumps the top
       500 answers of every valid and test question.
    3. *Expert arbiter*, fitted on valid (neither expert trained on valid) and scored on test. Arms: both experts with
       query-time cells; scores only; FreqDiff plus our query-time cells.

    **Time (guess, not measured on GPU).** Closure learner about 1-3 h per dataset. FreqDiff on GPU: unknown here,
    since it was only run on CPU in testing (about 12 min per epoch for ICEWS14). The log prints each epoch's time.

    **Results.** `hf://buckets/<bucket>/closure_experts/`: `results/*.json`, `reports/REPORT.md`, `logs/`.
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
    import types as _types
    ev = _types.ModuleType("ev")
    exec(compile(LIB_SRC, "ev_lib", "exec"), ev.__dict__)
    return (ev,)


@app.cell
def _(SMOKE, os):
    # ---- CONFIG (fixed before seeing any test result; no tuning on test) -------------------------------------------
    CFG = dict(
        datasets=["ICEWS14", "ICEWS18", "ICEWS05-15"],
        prefix="closure_experts",
        seed=0, lam=0.03, window=7, hist_cap=5000, hop_k=30, n_cand=300,
        ranker_train_quantile=0.4,    # T0: the arbiter learns from training questions after it ...
        crossfit_folds=4,             # ... in 4 time blocks, each with neural cells trained only on earlier days
        conf_queries=60000, ranker_queries=100000, trees=400, ranker_seeds=1, multi_seed_arms=["full"],
        neural=True, neural_refit=True, dim=500, epochs=100,
        graph=True, graph_dim=200, graph_k=3, graph_epochs=30, graph_refit_epochs=10,
        ckpt_every_min=10,
    )
    FD = dict(n_epochs=100, top_k=500, blend_k=50, every_min=10)   # FreqDiff: authors' default epochs and patience
    if SMOKE:
        CFG.update(datasets=["ICEWS14"], prefix="closure_experts_smoke", ranker_queries=3000, conf_queries=5000,
                   trees=50, dim=32, epochs=2, graph_dim=32, graph_epochs=1, graph_refit_epochs=1,
                   ckpt_every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
        FD.update(n_epochs=1, every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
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
@@CRED@@
    _b, _t, _src = ev.find_credentials(WORK, os.getcwd())
    STORE = ev.Store(WORK, _b, _t, prefix=CFG["prefix"], local_dir=os.path.abspath(_local) if _local else None)
    ev.set_logfile(os.path.join(WORK, "logs", f"{HOST}.log"))
    _ok, _msg = STORE.probe(HOST)
    ev.log(f"bucket {'(test folder)' if _local else _b} from {_src}: {'OK' if _ok else 'FAILED'} - {_msg}")
    if not _ok:
        raise RuntimeError("The Hugging Face bucket is not writable, so results would be lost. " + _msg)
    CLAIMS = ev.Claims(STORE, HOST)
    return CLAIMS, HOST, STORE, WORK


@app.cell
def _(WORK, ev, os):
    # ---- DATA AND CODE: RE-GCN splits (our learner) and the authors' FreqDiff repository ---------------------------
    RAW = ev.fetch_data(os.path.join(WORK, "data"), ev.download, ev.log)
    _fd_local = os.environ.get("EV_FD_REPO")    # offline test hook only (a local clone)
    FD_REPO = os.path.abspath(_fd_local) if _fd_local else ev.fetch_freqdiff(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    return FD_REPO, RAW, SHIMS


@app.cell
def _(CFG, CLAIMS, DEVICE, FD, FD_REPO, HOST, RAW, SHIMS, STORE, ev, np, os):
    # ---- RUN: per dataset, closure learner -> FreqDiff -> expert arbiter; finished steps are skipped ----------------
    import traceback, gc, pickle
    def _save_pickle(rel, obj):
        _p = STORE._lpath(rel); os.makedirs(os.path.dirname(_p), exist_ok=True)
        with open(_p + ".tmp", "wb") as _f:
            pickle.dump(obj, _f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(_p + ".tmp", _p)
        if not STORE.put(rel):
            raise RuntimeError(f"upload of {rel} failed")
    def _load_pickle(rel):
        if not STORE.get(rel):
            return None
        with open(STORE._lpath(rel), "rb") as _f:
            return pickle.load(_f)
    DONE = {}
    for _name in CFG["datasets"]:
        if STORE.read_json(f"results/blend_{_name}.json"):
            ev.log(f"{_name}: already done, skipped"); DONE[_name] = True; continue
        if not CLAIMS.try_claim(_name, 1):
            ev.log(f"{_name}: another machine is running it, skipped"); continue
        try:
            ev.log(f"{_name}: start on {HOST}")
            _D = ev.load_dataset(RAW, _name)
            # 1. closure learner (cross-fitted), with candidate dumps
            _cands = _load_pickle(f"cands/{_name}.pkl")
            if _cands is None:
                _cfg = dict(CFG); _cfg.pop("datasets"); _cfg.pop("prefix"); _every = _cfg.pop("ckpt_every_min")
                _ck = ev.PhaseCkpt(STORE, _name, _cfg, every_min=_every, log=ev.log)
                _sum, _arr = ev.run_dataset(_D, _cfg, ev.log, device=DEVICE, ck=_ck)
                _cands = {k: _arr.pop(k) for k in list(_arr) if k.endswith(("_cand", "_cand_score"))}
                _sum["host"] = HOST
                STORE.write_json(f"results/closure_{_name}.json", _sum)
                _save_pickle(f"cands/{_name}.pkl", _cands)
                ev.log(f"{_name}: closure learner test MRR {_sum['results']['test']['full']['MRR']:.4f}")
            # 2. FreqDiff (authors' code), resumable; dumps of the best-validation checkpoint
            _fd = _load_pickle(f"freqdiff/{_name}.pkl")
            if _fd is None:
                _fck = ev.PhaseCkpt(STORE, _name, dict(freqdiff=ev.FREQDIFF_COMMIT, **FD), every_min=FD["every_min"], log=ev.log)
                _fd = ev.run_freqdiff(FD_REPO, SHIMS, _name, FD["n_epochs"], ev.log, ck=_fck, topk=FD["top_k"],
                                      device_gpu=0, every_min=FD["every_min"])
                _save_pickle(f"freqdiff/{_name}.pkl", _fd)
                STORE.write_json(f"results/freqdiff_{_name}.json",
                                 {k: dict(MRR=float(np.mean(1.0 / v["frank"])), n=int(len(v["frank"]))) for k, v in _fd.items()})
            # 3. expert arbiter, fitted on valid, scored on test
            _src, _folder, _ = ev.DATASETS[_name]
            _bsum, _barr = ev.expert_arbiter(_D, _cands, _fd, os.path.join(FD_REPO, "data", _name),
                                             os.path.join(RAW, _folder), ev.log, kfd=FD["blend_k"], seed=CFG["seed"])
            _bsum["host"] = HOST
            _save_pickle(f"arrays/blend_{_name}.pkl", _barr)
            if not STORE.write_json(f"results/blend_{_name}.json", _bsum):
                raise RuntimeError("upload of the result failed")
            DONE[_name] = True
            ev.log(f"{_name}: ours {_bsum['test']['ours']:.4f}  FreqDiff {_bsum['test']['freqdiff']:.4f}  "
                   f"expert arbiter {_bsum['test']['blend']:.4f}  oracle {_bsum['oracle']:.4f}")
        except Exception as _e:  # noqa: BLE001
            STORE.write_json(f"results/{_name}.error.json", dict(error=repr(_e), traceback=traceback.format_exc(), host=HOST))
            ev.log(f"{_name}: FAILED {_e!r} (traceback in results/{_name}.error.json)")
        finally:
            CLAIMS.release(_name)
            STORE.put(f"logs/{HOST}.log")
            gc.collect()
    return (DONE,)


@app.cell
def _(CFG, DONE, STORE, ev, mo):
    # ---- REPORT ---------------------------------------------------------------------------------------------------
    PUBLISHED_FREQDIFF = {"ICEWS14": 50.9, "ICEWS18": 36.9, "ICEWS05-15": 54.7}
    _rows = ["| dataset | ours | FreqDiff (this run) | FreqDiff (paper) | expert arbiter | scores only | FreqDiff + our query-time cells | oracle | arbiter - best |",
             "|---|---|---|---|---|---|---|---|---|"]
    _sl = []
    for _n in CFG["datasets"]:
        _r = STORE.read_json(f"results/blend_{_n}.json")
        if not _r:
            _rows.append(f"| {_n} | not run yet | | | | | | | |"); continue
        _t = _r["test"]; _p = lambda x: f"{100 * x:.2f}"
        _best = max(_t["ours"], _t["freqdiff"], PUBLISHED_FREQDIFF[_n] / 100)
        _rows.append(f"| {_n} | {_p(_t['ours'])} | {_p(_t['freqdiff'])} | {PUBLISHED_FREQDIFF[_n]:.1f} | **{_p(_t['blend'])}** | "
                     f"{_p(_t['blend_scores_only'])} | {_p(_t['freqdiff_plus_query_time_cells'])} | {_p(_r['oracle'])} | "
                     f"{100 * (_t['blend'] - _best):+.2f} |")
        for _k, _v in sorted(_r["slices"].items()):
            _sl.append(f"| {_n} | {_k} | {100 * _v['share']:.0f}% | {_p(_v['ours'])} | {_p(_v['freqdiff'])} | {_p(_v['blend'])} |")
    REPORT = ("# Expert arbiter (test, time-aware filtered MRR x100)\n\n" + "\n".join(_rows)
              + "\n\n## By slice\n\n| dataset | slice | share | ours | FreqDiff | arbiter |\n|---|---|---|---|---|---|\n" + "\n".join(_sl))
    _p2 = STORE._lpath("reports/REPORT.md")
    ev.atomic_write_bytes(_p2, REPORT.encode())
    STORE.put("reports/REPORT.md")
    mo.md(REPORT)
    return


if __name__ == "__main__":
    app.run()
'''
NB = NB.replace("@@CRED@@", "\n".join(cred))
NB = NB.replace("""    import types as _types
    ev = _types.ModuleType("ev")""", "    LIB_SRC = r'''\n" + lib + "'''\n    import types as _types\n    ev = _types.ModuleType(\"ev\")")
open(OUT, "w").write(NB)
print("written", OUT, len(NB.splitlines()), "lines")
