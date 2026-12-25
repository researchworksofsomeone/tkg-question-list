"""Builds icml2027_full_molab.py: one marimo notebook holding the code of every notebook that produced the paper's
results (closure learner seeds on 6 datasets, seed ensemble + newcomer layer, FreqDiff, NADEx and CognTKE
reproductions, expert arbiter, ablation arms, witness levels, chess lab).

Libraries are taken verbatim from the notebooks that ran and merged by merge_lib.py.
Usage: python3 build_full_nb.py"""
import ast, os, re, subprocess, sys, tempfile

NB = "notebooks"
HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {"lib_cogn.py": "cogntke_0515_seed0_molab.py", "lib_nadex.py": "nadex_seed1_molab.py",
           "lib_ens.py": "closure_ensemble_molab.py", "lib_events.py": "closure_events_molab.py",
           "lib_chess.py": "../not_in_paper/notebooks/witness_closure_molab.py"}


def lib_of(path):
    src = open(path).read()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "LIB_SRC":
            return n.value.value
    raise RuntimeError(f"no LIB_SRC in {path}")


tmp = tempfile.mkdtemp()
for out, nb in SOURCES.items():
    open(os.path.join(tmp, out), "w").write(lib_of(os.path.join(NB, nb)))
subprocess.run([sys.executable, os.path.join(HERE, "merge_lib.py"), tmp, os.path.join(tmp, "lib_full.py")], check=True)
LIB_EV = open(os.path.join(tmp, "lib_full.py")).read()
LIB_WC = open(os.path.join(tmp, "lib_chess.py")).read()
TOKEN = ""

HEADER = '''# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "pandas",
#     "lightgbm",
#     "tqdm",
#     "chess",
#     "zstandard",
#     "psutil",
#     "huggingface_hub>=1.5",
# ]
# ///
# Witness levels and the closure learner (ICML 2027): the complete study in one notebook. No buttons, no time limit.
# Every result goes to the Hugging Face bucket; a stopped session resumes where it stopped.

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")
'''

INTRO = r'''
@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Witness levels and the closure learner: the complete study

    One notebook for every number in the paper. Run it top to bottom; there are no buttons and no switches.

    | stage | what runs | units |
    |---|---|---|
    | 1. closure learner | our method, 4 seeds (0-3), on ICEWS14, ICEWS18, ICEWS05-15, GDELT, YAGO, WIKI; per-question candidate dumps where later stages need them | 24 |
    | 2. FreqDiff | the authors' code (EMNLP 2026, pinned commit), seeds 2026 (their default), 1, 2, 3, on the three ICEWS sets and GDELT | 16 |
    | 3. expert arbiter | closure learner (seed 0) + FreqDiff (seed 2026), fitted on valid, scored on test; the two-model oracle | 3 |
    | 4. seed ensemble | 4-seed ensemble + newcomer layer, choices made on valid; per witness level | 5 |
    | 5. NADEx | the authors' code (Findings of EACL 2026, pinned commit), seeds 1, 2, 3: train with defaults, test with the README flags | 9 |
    | 6. CognTKE | the authors' code (AAAI 2025, pinned commit), README command: ICEWS14 seeds 0, 1, 2 and ICEWS05-15 seed 0, with score dumps | 4 |
    | 7. ablations | every cell group switched off in turn (9 arms), one run per dataset | 6 |
    | 8. witness levels | share of test questions per level; per-level MRR of each model and of the oracle | 6 |
    | 9. chess lab | 9 rule systems from Lichess: coverage, witness regressions, deletion, curation, closure learner vs transformer | grid |

    Then one report puts every result next to the published numbers.

    **Evaluation.** Time-aware filtered MRR, ties counted half, on the RE-GCN splits (ICEWS14 = RE-GCN's ICEWS14s).
    Every configuration was fixed before any test number was seen; nothing is tuned on test.

    **Several machines.** Open this notebook on more machines: each takes units nobody else is running (claims in
    the bucket). A unit whose inputs are not there yet waits for the machine that is making them.

    **Time** (one RTX 6000-class GPU, measured in our runs): closure learner per seed: ICEWS14 8.5 min, ICEWS18
    46 min, ICEWS05-15 40 min, YAGO 13 min, WIKI 36 min, GDELT about 3 h. NADEx per seed: ICEWS14 22 min,
    ICEWS18 4.9 h, ICEWS05-15 1.6 h. CognTKE: ICEWS14 51 min per seed, ICEWS05-15 about 14 h. Ablations: about the
    closure learner's time for one seed. Chess lab: about 19 h. FreqDiff: several hours per dataset and seed.

    **Results.** `hf://buckets/<bucket>/icml2027_full/<stage>/` (`results/`, `arrays/`, `cands/`, `ckpt/`), the chess
    lab in `icml2027_full/chess/`, the combined report in `icml2027_full/report/REPORT.md`, logs in
    `icml2027_full/logs/`. No retries: if a unit fails, the notebook stops at once with the full error.
    """)
    return
'''

CELLS = r'''
@app.cell
def _():
    # ---- SETUP --------------------------------------------------------------------------------------------------------
    import os, sys, subprocess, importlib, importlib.util, socket, time, json
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _need = {"lightgbm": "lightgbm", "tqdm": "tqdm", "pandas": "pandas", "scipy": "scipy", "chess": "chess",
             "zstandard": "zstandard", "psutil": "psutil", "huggingface_hub": "huggingface_hub>=1.5"}
    _missing = [_spec for _mod, _spec in _need.items() if importlib.util.find_spec(_mod) is None]
    try:
        from importlib.metadata import version as _version
        if importlib.util.find_spec("huggingface_hub") and tuple(
                int(x) for x in _version("huggingface_hub").split(".")[:2]) < (1, 5):
            _missing.append("huggingface_hub>=1.5")
    except Exception:  # noqa: BLE001
        pass
    if _missing:
        print("installing", _missing, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *_missing], check=True)
        importlib.invalidate_caches()
    import marimo as mo
    import numpy as np
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SMOKE = os.environ.get("EV_SMOKE") == "1"   # offline test hook only; never set on molab
    WORK = os.path.abspath(os.environ.get("EV_WORK", "icml2027_full_work"))
    os.makedirs(WORK, exist_ok=True)
    HOST = f"{socket.gethostname()}-{os.getpid()}"
    T_START = time.time()
    print("device:", DEVICE, "| torch", torch.__version__, "| work folder", WORK, "| smoke test" if SMOKE else "")
    return DEVICE, HOST, SMOKE, T_START, WORK, importlib, json, mo, np, os, sys, time, torch


@app.cell
def _(SMOKE, os):
    # ---- CONFIG (fixed before seeing any test result; no tuning on test) ------------------------------------------------
    ROOT = "icml2027_full"
    ALL6 = ["ICEWS14", "ICEWS18", "ICEWS05-15", "GDELT", "YAGO", "WIKI"]
    ICEWS = ["ICEWS14", "ICEWS18", "ICEWS05-15"]
    STUDY = dict(
        closure_datasets=ALL6, closure_seeds=[0, 1, 2, 3],
        freqdiff_datasets=ICEWS + ["GDELT"], freqdiff_seeds=[2026, 1, 2, 3],     # 2026 = the authors' default seed
        arbiter_datasets=ICEWS,
        ensemble_datasets=ICEWS + ["YAGO", "WIKI"],
        nadex_datasets=ICEWS, nadex_seeds=[1, 2, 3],
        cogntke_units=[("ICEWS14", 0), ("ICEWS14", 1), ("ICEWS14", 2), ("ICEWS05-15", 0)],
        ablation_datasets=ALL6,
        witness_datasets=ALL6, witness_with_models=ICEWS,
        chess=True,
    )
    # the closure learner: one configuration for every dataset and seed
    CLOSURE = dict(
        seed=0, lam=0.03, window=7, hist_cap=5000, hop_k=30, n_cand=300,
        ranker_train_quantile=0.4,    # T0: the arbiter learns from training questions after it ...
        crossfit_folds=4,             # ... in 4 time blocks, each with neural cells trained only on earlier days
        conf_queries=60000, ranker_queries=100000, trees=400, ranker_seeds=1, multi_seed_arms=["full"],
        neural=True, neural_refit=True, dim=500, epochs=100,
        graph=True, graph_dim=200, graph_k=3, graph_epochs=30, graph_refit_epochs=10,
        ckpt_every_min=10,
    )
    # ablations: every feature group switched off in turn (one arbiter per arm, same candidates)
    ABLATION = dict(
        seed=0, lam=0.03, window=7, hist_cap=5000, hop_k=30, n_cand=300,
        ranker_train_quantile=0.75, conf_queries=60000, ranker_queries=20000, trees=400, ranker_seeds=3,
        multi_seed_arms=["full", "no_neural"], neural=True, neural_refit=True, dim=500, epochs=100,
        graph=True, graph_dim=200, graph_k=3, graph_epochs=30, graph_refit_epochs=10, ckpt_every_min=10,
        arms=["full", "no_neural", "no_graph_cell", "no_name_cells", "no_two_hop", "no_rule_cells", "no_popularity",
              "cells_only_recurrency", "neural_only"],
    )
    FD = dict(n_epochs=100, top_k=500, top_k_by_dataset={"GDELT": 10}, blend_k=50, every_min=10)   # authors' defaults
    NADEX = dict(n_epochs=100, top_k=10, every_min=10)    # authors' default epochs; patience 20 is their default too
    COGN = dict(n_epochs=20, every_min=10)                # the README command's 20 epochs
    if SMOKE:
        STUDY.update(closure_datasets=["ICEWS14"], closure_seeds=[0, 1], freqdiff_datasets=["ICEWS14"],
                     freqdiff_seeds=[2026], arbiter_datasets=["ICEWS14"], ensemble_datasets=["ICEWS14"],
                     nadex_datasets=["ICEWS14"], nadex_seeds=[1], cogntke_units=[("ICEWS14", 0)],
                     ablation_datasets=["ICEWS14"], witness_datasets=["ICEWS14"], witness_with_models=["ICEWS14"],
                     chess=False)
        _small = dict(ranker_queries=3000, conf_queries=5000, trees=50, dim=32, epochs=2, graph_dim=32,
                      graph_epochs=1, graph_refit_epochs=1, ckpt_every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
        CLOSURE.update(_small); ABLATION.update(_small, ranker_seeds=2)
        for _d in (FD, NADEX, COGN):
            _d.update(n_epochs=1, every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
        ROOT = "icml2027_full_smoke"
    return ABLATION, CLOSURE, COGN, FD, NADEX, ROOT, STUDY


@app.cell
def _(WORK, importlib, os, sys):
    # ---- LIBRARY (bucket, claims, closure cells, ensemble, FreqDiff / NADEx / CognTKE drivers, expert arbiter) --------
    # Written to WORK/code/ev_lib.py and imported, so tracebacks show real line numbers.
    LIB_SRC = r\'\'\'__LIB_EV__\'\'\'
    _path = os.path.join(WORK, "code", "ev_lib.py")
    os.makedirs(os.path.dirname(_path), exist_ok=True)
    with open(_path, "w") as _f:
        _f.write(LIB_SRC)
    _spec = importlib.util.spec_from_file_location("ev_lib", _path)
    ev = importlib.util.module_from_spec(_spec)
    sys.modules["ev_lib"] = ev
    _spec.loader.exec_module(ev)
    print(f"event library loaded: {len(LIB_SRC.splitlines())} lines", flush=True)
    return (ev,)


@app.cell
def _(HOST, ROOT, WORK, ev, os):
    # ---- BUCKET: credentials, probe (stops here if results could not be saved) -------------------------------------------
    # Settings you supply: HF_BUCKET (owner/name of a Hugging Face storage bucket you can write to) and HF_TOKEN. Or set the
    # *_LOCAL_BUCKET variable below to a folder; then nothing is uploaded and no account is needed.
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _local = os.environ.get("EV_LOCAL_BUCKET")   # a folder to use instead of a bucket
    HF_BUCKET, HF_TOKEN, _src = ev.find_credentials(WORK, os.getcwd())
    STORE = ev.Store(os.path.join(WORK, "store"), HF_BUCKET, HF_TOKEN, prefix=ROOT,
                     local_dir=os.path.abspath(_local) if _local else None)
    LOG_REL = f"logs/{HOST}.log"
    ev.set_logfile(STORE._lpath(LOG_REL))
    _ok, _msg = STORE.probe(HOST)
    ev.log(f"bucket {'(test folder)' if _local else HF_BUCKET}/{ROOT} from {_src}: {'OK' if _ok else 'FAILED'} - {_msg}")
    if not _ok:
        raise RuntimeError("The Hugging Face bucket is not writable, so results would be lost. " + _msg)
    CLAIMS = ev.Claims(STORE, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = stopped
    return CLAIMS, HF_BUCKET, HF_TOKEN, LOG_REL, STORE


@app.cell
def _(STUDY, WORK, ev, os):
    # ---- DATA AND CODE: the RE-GCN splits (our learner) and the three authors' repositories at pinned commits ------------
    RAW = ev.fetch_data(os.path.join(WORK, "data"), ev.download, ev.log)
    for _name in STUDY["closure_datasets"]:
        _src, _folder, _ = ev.DATASETS[_name]
        if not os.path.exists(os.path.join(RAW, _folder, "test.txt")):
            raise FileNotFoundError(f"{_name}: {os.path.join(RAW, _folder, 'test.txt')} is missing after the download")
    _fd_local = os.environ.get("EV_FD_REPO")    # offline test hook only (a local clone)
    FD_REPO = os.path.abspath(_fd_local) if _fd_local else ev.fetch_freqdiff(WORK, ev.log)
    NADEX_REPO = ev.fetch_nadex(WORK, ev.log)
    COGN_REPO = ev.fetch_cogn(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    COGN_SHIMS = ev.write_cogn_shims(WORK)
    EXTERNAL = [FD_REPO, NADEX_REPO, COGN_REPO, SHIMS, COGN_SHIMS]   # code bases kept apart inside this one kernel
    return COGN_REPO, COGN_SHIMS, EXTERNAL, FD_REPO, NADEX_REPO, RAW, SHIMS


@app.cell
def _(COGN_REPO, COGN_SHIMS, EXTERNAL, FD_REPO, NADEX_REPO, SHIMS, STUDY, ev):
    # ---- PREFLIGHT: every file each external code base reads, its imports and patched loops, before any training -------
    for _name in STUDY["freqdiff_datasets"]:
        ev.isolate_external(EXTERNAL)
        ev.freqdiff_preflight(FD_REPO, SHIMS, _name, ev.log)
    for _name in STUDY["nadex_datasets"]:
        ev.isolate_external(EXTERNAL)
        ev.nadex_preflight(NADEX_REPO, SHIMS, _name, ev.log)
    for _name in sorted({_n for _n, _s in STUDY["cogntke_units"]}):
        ev.isolate_external(EXTERNAL)
        ev.cogn_preflight(COGN_REPO, COGN_SHIMS, _name, ev.log)
    ev.isolate_external(EXTERNAL)
    PREFLIGHT_OK = True
    return (PREFLIGHT_OK,)


@app.cell
def _(CLAIMS, HOST, LOG_REL, STORE, ev, os):
    # ---- UNIT RUNNER: skips finished units, waits for inputs another machine is making, stops at the first failure -----
    import traceback, gc, pickle
    import time as _time

    def save_pickle(rel, obj):
        _p = STORE._lpath(rel)
        os.makedirs(os.path.dirname(_p), exist_ok=True)
        with open(_p + ".tmp", "wb") as _f:
            pickle.dump(obj, _f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(_p + ".tmp", _p)
        if not STORE.put(rel):
            raise RuntimeError(f"upload of {rel} failed")

    def load_pickle(rel):
        if not STORE.get(rel):
            raise FileNotFoundError(f"{STORE.prefix}/{rel} is not in the bucket")
        with open(STORE._lpath(rel), "rb") as _f:
            return pickle.load(_f)

    def put_json(rel, obj):
        if not STORE.write_json(rel, obj):
            raise RuntimeError(f"upload of {rel} failed")

    def run_stage(stage, units):
        """units: list of (unit name, result path, function, list of result paths it needs)."""
        done = {}
        while True:
            waiting = []
            for unit, rel, fn, needs in units:
                if unit in done:
                    continue
                if STORE.read_json(rel):
                    ev.log(f"{unit}: already done, skipped"); done[unit] = True; continue
                missing = [n for n in needs if not STORE.read_json(n)]
                if missing:
                    waiting.append(f"{unit} (needs {missing[0]})"); continue
                if not CLAIMS.try_claim(unit, 1):
                    _c = CLAIMS.holder(unit) or {}
                    ev.log(f"{unit}: running on {_c.get('host', '?')}; this machine takes it over after "
                           f"{CLAIMS.stale / 60:.0f} min of silence and resumes it from its last checkpoint")
                    waiting.append(unit); continue
                try:
                    ev.log(f"{unit}: start on {HOST}")
                    fn()
                    done[unit] = True
                except Exception as _e:  # noqa: BLE001
                    _tb = traceback.format_exc()
                    STORE.write_json(f"{stage}/results/{unit}.error.json",
                                     dict(error=f"{type(_e).__name__}: {_e}", traceback=_tb, host=HOST))
                    ev.log(f"{unit}: FAILED: {type(_e).__name__}: {_e}\n{_tb}")
                    CLAIMS.release(unit); STORE.put(LOG_REL)
                    raise RuntimeError(f"{unit} failed: {type(_e).__name__}: {_e}. The notebook stopped here; "
                                       f"nothing else ran.") from None
                finally:
                    CLAIMS.release(unit)
                    STORE.put(LOG_REL)
                    gc.collect()
            if not waiting:
                break
            ev.log(f"{stage}: waiting for {waiting}; checking again in 5 min")
            _time.sleep(300)
        ev.log(f"stage {stage}: {len(done)} units done")
        return done

    return load_pickle, put_json, run_stage, save_pickle


@app.cell
def _(CLOSURE, DEVICE, HOST, PREFLIGHT_OK, RAW, STUDY, ev, put_json, run_stage, save_pickle):
    # ---- STAGE 1: closure learner, every dataset and seed -----------------------------------------------------------------
    import time as _t1

    def _ours(name, seed):
        _t0 = _t1.time()
        _D = ev.load_dataset(RAW, name)
        _cfg = dict(CLOSURE)
        _every = _cfg.pop("ckpt_every_min")
        _cfg["seed"] = seed
        _cfg["dump_candidates"] = name in STUDY["ensemble_datasets"] or name in STUDY["arbiter_datasets"]
        _ck = ev.PhaseCkpt(ev_store := STORE_REF[0], f"ours_{name}_seed{seed}", _cfg, every_min=_every, log=ev.log)
        _sum, _arr = ev.run_dataset(_D, _cfg, ev.log, device=DEVICE, ck=_ck)
        if _cfg["dump_candidates"]:
            _cands = {k: _arr.pop(k) for k in list(_arr) if k.endswith(("_cand", "_cand_score"))}
            if set(_cands) != {"valid_cand", "valid_cand_score", "test_cand", "test_cand_score"}:
                raise RuntimeError(f"candidate dumps missing: got {sorted(_cands)}")
            save_pickle(f"closure/cands/{name}_seed{seed}.pkl", _cands)
        _sum.update(host=HOST, dataset=name, seed=seed, wall_h=(_t1.time() - _t0) / 3600)
        put_json(f"closure/results/ours_{name}_seed{seed}.json", _sum)
        ev.log(f"ours_{name}_seed{seed}: test MRR {_sum['results']['test']['full']['MRR']:.4f} ({_sum['wall_h']:.2f} h)")

    DONE_CLOSURE = run_stage("closure", [
        (f"ours_{_n}_seed{_s}", f"closure/results/ours_{_n}_seed{_s}.json", (lambda n=_n, s=_s: _ours(n, s)), [])
        for _n in STUDY["closure_datasets"] for _s in STUDY["closure_seeds"]])
    return (DONE_CLOSURE,)
'''

# STORE is needed inside _ours; marimo passes it as an argument. Keep the cell's code simple: replace the helper hack.
CELLS = CELLS.replace("ev_store := STORE_REF[0]", "STORE").replace(
    "def _(CLOSURE, DEVICE, HOST, PREFLIGHT_OK, RAW, STUDY, ev, put_json, run_stage, save_pickle):",
    "def _(CLOSURE, DEVICE, HOST, PREFLIGHT_OK, RAW, STORE, STUDY, ev, put_json, run_stage, save_pickle):")

CELLS += r'''

@app.cell
def _(DONE_CLOSURE, EXTERNAL, FD, FD_REPO, HOST, SHIMS, STORE, STUDY, ev, np, put_json, run_stage, save_pickle):
    # ---- STAGE 2: FreqDiff, the authors' code, every dataset and seed -------------------------------------------------------
    import time as _t2

    def _freqdiff(name, seed):
        _t0 = _t2.time()
        ev.isolate_external(EXTERNAL, ev.log)
        _topk = FD["top_k_by_dataset"].get(name, FD["top_k"])
        _fck = ev.PhaseCkpt(STORE, f"freqdiff_{name}_seed{seed}",
                            dict(freqdiff=ev.FREQDIFF_COMMIT, seed=seed, n_epochs=FD["n_epochs"], top_k=_topk,
                                 every_min=FD["every_min"]), every_min=FD["every_min"], log=ev.log)
        _fd = ev.run_freqdiff(FD_REPO, SHIMS, name, FD["n_epochs"], ev.log, ck=_fck, topk=_topk, device_gpu=0,
                              every_min=FD["every_min"], extra_argv=("--seed", str(seed)))
        if seed == STUDY["freqdiff_seeds"][0] and name in STUDY["arbiter_datasets"]:
            save_pickle(f"freqdiff/dumps/{name}.pkl", _fd)          # top-k scores of every question, for the arbiter
        _res = {k: dict(MRR=float(np.mean(1.0 / v["frank"])), hits1=float(np.mean(v["frank"] <= 1)),
                        hits3=float(np.mean(v["frank"] <= 3)), hits10=float(np.mean(v["frank"] <= 10)),
                        n=int(len(v["frank"]))) for k, v in _fd.items()}
        _res.update(dataset=name, seed=seed, host=HOST, commit=ev.FREQDIFF_COMMIT, wall_h=(_t2.time() - _t0) / 3600)
        put_json(f"freqdiff/results/freqdiff_{name}_seed{seed}.json", _res)
        ev.log(f"freqdiff_{name}_seed{seed}: valid {_res['valid']['MRR']:.4f}  test {_res['test']['MRR']:.4f} "
               f"({_res['wall_h']:.2f} h)")

    DONE_FREQDIFF = run_stage("freqdiff", [
        (f"freqdiff_{_n}_seed{_s}", f"freqdiff/results/freqdiff_{_n}_seed{_s}.json", (lambda n=_n, s=_s: _freqdiff(n, s)), [])
        for _n in STUDY["freqdiff_datasets"] for _s in STUDY["freqdiff_seeds"]])
    ev.isolate_external(EXTERNAL)
    return (DONE_FREQDIFF,)


@app.cell
def _(DONE_FREQDIFF, EXTERNAL, FD, FD_REPO, HOST, RAW, STUDY, ev, load_pickle, os, put_json, run_stage, save_pickle):
    # ---- STAGE 3: expert arbiter (closure learner seed 0 + FreqDiff seed 2026), fitted on valid, scored on test -----------
    def _arbiter(name):
        _D = ev.load_dataset(RAW, name)
        _cands = load_pickle(f"closure/cands/{name}_seed0.pkl")
        _fd = load_pickle(f"freqdiff/dumps/{name}.pkl")
        ev.isolate_external(EXTERNAL)
        ev._prepare_data(FD_REPO, name, ev.log)                     # FreqDiff's own splits (unzipped once)
        _src, _folder, _ = ev.DATASETS[name]
        _bsum, _barr = ev.expert_arbiter(_D, _cands, _fd, os.path.join(FD_REPO, "data", name),
                                         os.path.join(RAW, _folder), ev.log, kfd=FD["blend_k"], seed=0)
        _bsum.update(host=HOST, dataset=name)
        save_pickle(f"arbiter/arrays/blend_{name}.pkl", _barr)
        put_json(f"arbiter/results/blend_{name}.json", _bsum)
        ev.log(f"{name}: ours {_bsum['test']['ours']:.4f}  FreqDiff {_bsum['test']['freqdiff']:.4f}  "
               f"expert arbiter {_bsum['test']['blend']:.4f}  oracle {_bsum['oracle']:.4f}")

    _s0 = STUDY["freqdiff_seeds"][0]
    DONE_ARBITER = run_stage("arbiter", [
        (f"arbiter_{_n}", f"arbiter/results/blend_{_n}.json", (lambda n=_n: _arbiter(n)),
         [f"closure/results/ours_{_n}_seed0.json", f"freqdiff/results/freqdiff_{_n}_seed{_s0}.json"])
        for _n in STUDY["arbiter_datasets"]])
    return (DONE_ARBITER,)


@app.cell
def _(DONE_ARBITER, HOST, RAW, STUDY, ev, load_pickle, np, put_json, run_stage, save_pickle):
    # ---- STAGE 4: 4-seed ensemble + newcomer layer (combination and layer chosen on valid; test scored once) -------------
    def _ensemble(name):
        _D = ev.load_dataset(RAW, name)
        _dumps = [load_pickle(f"closure/cands/{name}_seed{_s}.pkl") for _s in STUDY["closure_seeds"]]
        _grp = ev.name_quotients(_D["names"], _D["name"])[0]
        ev.log(f"{name}: ensemble of {len(_dumps)} seeds")
        _sum, _arr = ev.seed_ensemble(_D, _dumps, _grp, ev.log)
        del _dumps
        _M = ev.EventCells(_D)
        _lev = ev.witness_levels(_M, _arr["test_q"], ev.log)
        _arr["test_witness"] = _lev
        _sum["by_witness_test"] = {}
        for _k, _lname in ev.WITNESS_LEVELS:
            _m = _lev == _k
            _sum["by_witness_test"][_lname] = dict(
                n=int(_m.sum()), **{_a: (float(_arr[f"test_{_a}"][_m].mean()) if _m.any() else None)
                                    for _a in [f"seed{i}" for i in range(len(STUDY["closure_seeds"]))]
                                    + [_sum["combination"], "final"]})
        _single = [_sum["test"][f"seed{i}"] for i in range(len(STUDY["closure_seeds"]))]
        _sum.update(dataset=name, host=HOST, single_seed_mean=float(np.mean(_single)),
                    single_seed_sd=float(np.std(_single, ddof=1)) if len(_single) > 1 else None)
        save_pickle(f"ensemble/arrays/ensemble_{name}.pkl", dict(_arr))
        put_json(f"ensemble/results/ensemble_{name}.json", _sum)
        ev.log(f"{name}: single seeds {100 * _sum['single_seed_mean']:.2f} mean  |  ensemble "
               f"({_sum['combination']}) {100 * _sum['test'][_sum['combination']]:.2f}  |  with newcomer layer "
               f"{100 * _sum['final']['test']:.2f} (layer {'on' if _sum['newcomer_layer']['used'] else 'off'})")

    DONE_ENSEMBLE = run_stage("ensemble", [
        (f"ensemble_{_n}", f"ensemble/results/ensemble_{_n}.json", (lambda n=_n: _ensemble(n)),
         [f"closure/results/ours_{_n}_seed{_s}.json" for _s in STUDY["closure_seeds"]])
        for _n in STUDY["ensemble_datasets"]])
    return (DONE_ENSEMBLE,)


@app.cell
def _(DONE_ENSEMBLE, EXTERNAL, HOST, NADEX, NADEX_REPO, SHIMS, STORE, STUDY, ev, np, put_json, run_stage):
    # ---- STAGE 5: NADEx, the authors' code: train with defaults, then the README test command -----------------------------
    import time as _t5

    def _metrics(out):
        return {k: dict(MRR=float(np.mean(1.0 / v["frank"])), hits1=float(np.mean(v["frank"] <= 1)),
                        hits3=float(np.mean(v["frank"] <= 3)), hits10=float(np.mean(v["frank"] <= 10)),
                        n=int(len(v["frank"]))) for k, v in out.items()}

    def _nadex(name, seed):
        _t0 = _t5.time()
        ev.isolate_external(EXTERNAL, ev.log)
        _ck = ev.PhaseCkpt(STORE, f"nadex_{name}_seed{seed}", dict(nadex=ev.NADEX_COMMIT, seed=seed, **NADEX),
                           every_min=NADEX["every_min"], log=ev.log)
        # phase 1: the authors' training run (default flags); its own final test of the best checkpoint
        _p1 = STORE.read_json(f"nadex/results/nadex_{name}_seed{seed}.train.json")
        if not _p1:
            _out = ev.run_nadex(NADEX_REPO, SHIMS, name, NADEX["n_epochs"], seed, ev.log, ck=_ck, topk=NADEX["top_k"],
                                device_gpu=0, every_min=NADEX["every_min"])
            _st = _ck.load("fd_state")
            _p1 = dict(default_flags=_metrics(_out), best_epoch=int(_st["best"][2]), last_epoch=int(_st["epoch"]),
                       train_wall_h=(_t5.time() - _t0) / 3600)
            put_json(f"nadex/results/nadex_{name}_seed{seed}.train.json", _p1)
        # phase 2: the authors' --test run with the README flags for this dataset
        _t1 = _t5.time()
        ev.isolate_external(EXTERNAL)
        _out = ev.run_nadex(NADEX_REPO, SHIMS, name, NADEX["n_epochs"], seed, ev.log, ck=_ck, test_only=True,
                            topk=NADEX["top_k"], device_gpu=0, every_min=NADEX["every_min"])
        _res = dict(_metrics(_out), default_flags=_p1["default_flags"],
                    readme_flags=ev.NADEX_TEST_FLAGS[ev.NADEX_NAME[name]], best_epoch=_p1["best_epoch"],
                    last_epoch=_p1["last_epoch"], dataset=name, seed=seed, host=HOST, commit=ev.NADEX_COMMIT,
                    port_fixes=[w for *_x, w in ev.NADEX_PORT_FIXES],
                    wall_h=_p1["train_wall_h"] + (_t5.time() - _t1) / 3600)
        put_json(f"nadex/results/nadex_{name}_seed{seed}.json", _res)
        ev.log(f"nadex_{name}_seed{seed}: test MRR {_res['test']['MRR']:.4f} with the README flags, "
               f"{_res['default_flags']['test']['MRR']:.4f} with default flags ({_res['wall_h']:.1f} h)")

    DONE_NADEX = run_stage("nadex", [
        (f"nadex_{_n}_seed{_s}", f"nadex/results/nadex_{_n}_seed{_s}.json", (lambda n=_n, s=_s: _nadex(n, s)), [])
        for _s in STUDY["nadex_seeds"] for _n in STUDY["nadex_datasets"]])
    ev.isolate_external(EXTERNAL)
    return (DONE_NADEX,)


@app.cell
def _(COGN, COGN_REPO, COGN_SHIMS, DONE_NADEX, EXTERNAL, HOST, STORE, STUDY, ev, put_json, run_stage):
    # ---- STAGE 6: CognTKE, the authors' code with the README command; score dumps of the best-validation epoch -----------
    import io as _io
    import time as _t6

    def _cogn(name, seed):
        _t0 = _t6.time()
        ev.isolate_external(EXTERNAL, ev.log)
        _ck = ev.PhaseCkpt(STORE, f"cogntke_{name}_seed{seed}", dict(cogntke=ev.COGN_COMMIT, seed=seed, **COGN),
                           every_min=COGN["every_min"], log=ev.log)
        _rel = f"cogntke/arrays/cogntke_{name}_seed{seed}_best.npz"

        def _dump_cb(epoch, dumps):
            # every new best validation epoch: top-100 entities and scores for each valid and test question
            _buf = _io.BytesIO()
            ev.np.savez_compressed(_buf, epoch=ev.np.int64(epoch),
                                   **{f"{_sp}_{_k}": _v for _sp, _d in dumps.items() for _k, _v in _d.items()})
            ev.atomic_write_bytes(STORE._lpath(_rel), _buf.getvalue())
            if not STORE.put(_rel):
                raise RuntimeError(f"upload of the score dump {_rel} failed")
            ev.log(f"    CognTKE {name}: score dump of epoch {epoch} saved to the bucket "
                   f"({len(_buf.getvalue()) / 1e6:.0f} MB)")

        _hist, _summ = ev.run_cogn(COGN_REPO, COGN_SHIMS, name, COGN["n_epochs"], seed, ev.log, ck=_ck,
                                   every_min=COGN["every_min"], dump_cb=_dump_cb)
        if not STORE.get(_rel, force=True):
            raise RuntimeError(f"the score dump {_rel} is not in the bucket")
        with ev.np.load(STORE._lpath(_rel)) as _z:
            _de = int(_z["epoch"])
        if _de != _summ["best_epoch"]:
            raise RuntimeError(f"the score dump is from epoch {_de}, but the best validation epoch is {_summ['best_epoch']}")
        _res = dict(_summ, history=_hist, dataset=name, seed=seed, host=HOST, commit=ev.COGN_COMMIT, args=ev.COGN_ARGS,
                    port_fixes=ev.COGN_PORT_FIXES, wall_h=(_t6.time() - _t0) / 3600, score_dump=_rel)
        put_json(f"cogntke/results/cogntke_{name}_seed{seed}.json", _res)
        ev.log(f"cogntke_{name}_seed{seed}: test MRR {_res['test']['MRR']:.4f} (authors' ranking), "
               f"{_res['ties_half']['test']['MRR']:.4f} (ties half) ({_res['wall_h']:.1f} h this session)")

    DONE_COGN = run_stage("cogntke", [
        (f"cogntke_{_n}_seed{_s}", f"cogntke/results/cogntke_{_n}_seed{_s}.json", (lambda n=_n, s=_s: _cogn(n, s)), [])
        for _n, _s in STUDY["cogntke_units"]])
    ev.isolate_external(EXTERNAL)
    return (DONE_COGN,)


@app.cell
def _(ABLATION, DEVICE, DONE_COGN, HOST, RAW, STORE, STUDY, ev, np, os, put_json, run_stage):
    # ---- STAGE 7: ablations, every cell group switched off in turn (same candidates, one arbiter per arm) ------------------
    def _ablation(name):
        _D = ev.load_dataset(RAW, name)
        _cfg = dict(ABLATION)
        _every = _cfg.pop("ckpt_every_min")
        _ck = ev.PhaseCkpt(STORE, f"ablation_{name}", _cfg, every_min=_every, log=ev.log)
        _sum, _arr = ev.run_dataset(_D, _cfg, ev.log, device=DEVICE, ck=_ck)
        _sum.update(host=HOST, dataset=name)
        _rel = f"ablation/arrays/{name}.npz"
        _p = STORE._lpath(_rel)
        os.makedirs(os.path.dirname(_p), exist_ok=True)
        np.savez_compressed(_p + ".tmp.npz", **_arr)
        os.replace(_p + ".tmp.npz", _p)
        if not STORE.put(_rel):
            raise RuntimeError(f"upload of {_rel} failed")
        put_json(f"ablation/results/{name}.json", _sum)
        _t = _sum["results"]["test"]
        ev.log(f"ablation {name}: " + "  ".join(f"{a} {100 * _t[a]['MRR']:.2f}" for a in ABLATION["arms"] if a in _t))

    DONE_ABLATION = run_stage("ablation", [
        (f"ablation_{_n}", f"ablation/results/{_n}.json", (lambda n=_n: _ablation(n)), [])
        for _n in STUDY["ablation_datasets"]])
    return (DONE_ABLATION,)


@app.cell
def _(DONE_ABLATION, HOST, RAW, STORE, STUDY, ev, load_pickle, np, put_json, run_stage):
    # ---- STAGE 8: witness levels per dataset; per-level MRR of each model and of the two-model oracle --------------------
    def _mrr_by_level(lev, rr):
        out = {}
        for _k, _lname in ev.WITNESS_LEVELS:
            _m = lev == _k
            out[_lname] = dict(n=int(_m.sum()), MRR=float(rr[_m].mean()) if _m.any() else None,
                               hits1=float((rr[_m] == 1).mean()) if _m.any() else None)
        return out

    def _witness(name):
        _D = ev.load_dataset(RAW, name)
        _M = ev.EventCells(_D)
        _Q = _M.te[np.argsort(_M.te[:, 3], kind="stable")]
        _lev = ev.witness_levels(_M, _Q, ev.log)
        _res = dict(dataset=name, n_test=int(len(_Q)), host=HOST,
                    share={_lname: float(np.mean(_lev == _k)) for _k, _lname in ev.WITNESS_LEVELS})
        if name in STUDY["witness_with_models"]:
            _arr = load_pickle(f"arbiter/arrays/blend_{name}.pkl")
            _pos = {}
            for _i, _q in enumerate(map(tuple, _Q.tolist())):
                _pos.setdefault(_q, []).append(_i)
            _ix = np.array([_pos[tuple(_k)].pop(0) for _k in _arr["keys"].tolist()])
            _l = _lev[_ix]
            _res["models"] = {_a: _mrr_by_level(_l, _arr[_a].astype(float)) for _a in ("ours", "freqdiff", "blend")}
            _res["models"]["oracle"] = _mrr_by_level(_l, np.maximum(_arr["ours"], _arr["freqdiff"]).astype(float))
        put_json(f"witness/results/witness_{name}.json", _res)
        ev.log(f"{name}: " + "  ".join(f"{_n.split()[0]} {100 * _v:.1f}%" for _n, _v in _res["share"].items()))

    DONE_WITNESS = run_stage("witness", [
        (f"witness_{_n}", f"witness/results/witness_{_n}.json", (lambda n=_n: _witness(n)),
         [f"arbiter/results/blend_{_n}.json"] if _n in STUDY["witness_with_models"] else [])
        for _n in STUDY["witness_datasets"]])
    return (DONE_WITNESS,)


@app.cell
def _(WORK, importlib, os, sys):
    # ---- CHESS LIBRARY: data builders, models, statistics, experiment units, reports (one module, `wc`) -----------------
    WC_SRC = r\'\'\'__LIB_WC__\'\'\'
    _path = os.path.join(WORK, "chess", "code", "wc_lib.py")
    os.makedirs(os.path.dirname(_path), exist_ok=True)
    with open(_path, "w") as _f:
        _f.write(WC_SRC)
    _spec = importlib.util.spec_from_file_location("wc_lib", _path)
    wc = importlib.util.module_from_spec(_spec)
    sys.modules["wc_lib"] = wc
    _spec.loader.exec_module(wc)
    print(f"chess library loaded: {len(WC_SRC.splitlines())} lines", flush=True)
    return (wc,)


@app.cell
def _(ROOT, json, os):
    # ---- CHESS CONFIGURATION: every pre-registered number of the chess lab --------------------------------------------------
    CHESS_CFG = dict(
        bucket_prefix=f"{ROOT}/chess",
        domains=["chess"],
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
        candidates=dict(enabled=True, n_boot=200, min_items=300, collision_tol=0.10, collision_draws=5,
                        detect_collisions=10, holonomy_pairs=6),
        closure=dict(enabled=True, n_boot=500, min_collisions=3, comp_check=4000, verdict_size=dict(chess=1000),
                     w2_size=dict(chess=100)),
    )
    _ov = os.environ.get("WC_CFG_OVERRIDE")  # offline test hook only

    def _merge(a, b):
        for k, v in b.items():
            if isinstance(v, dict) and isinstance(a.get(k), dict):
                _merge(a[k], v)
            else:
                a[k] = v
    if _ov:
        _merge(CHESS_CFG, json.load(open(_ov)) if os.path.exists(_ov) else json.loads(_ov))
    return (CHESS_CFG,)


@app.cell
def _(CHESS_CFG, DONE_WITNESS, HF_BUCKET, HF_TOKEN, HOST, STUDY, T_START, WORK, mo, os, torch, wc):
    # ---- STAGE 9: chess lab (witness closure on 9 rule systems); its own bucket folder, claims and resume ---------------
    if not STUDY["chess"]:
        CHESS_MD = "chess lab switched off in this run"
    else:
        import psutil
        _wcwork = os.path.join(WORK, "chess")
        _local = os.environ.get("WC_LOCAL_BUCKET")  # offline test hook only
        _wc_store = wc.Store(_wcwork, HF_BUCKET, HF_TOKEN, prefix=CHESS_CFG["bucket_prefix"], local_dir=_local or None)
        _ok, _msg = _wc_store.probe(HOST)
        if not _ok:
            raise RuntimeError(f"chess lab: the bucket is not usable ({_msg})")
        if torch.cuda.is_available():
            _p = torch.cuda.get_device_properties(0)
            torch.cuda.set_per_process_memory_fraction(min(70.0 / (_p.total_memory / 1e9), 0.95))  # 70 GB budget
        _workers = max(1, min((os.cpu_count() or 2) - 1, 12))
        print(f"chess lab: RAM {psutil.virtual_memory().total / 1e9:.0f} GB, {_workers} parsing workers", flush=True)
        wc.set_logfile(os.path.join(_wcwork, "logs", f"{HOST}.log"))
        _ctx = wc.make_ctx(_wcwork, CHESS_CFG, _wc_store, HOST, T_START + CHESS_CFG["session_hours"] * 3600, _workers)
        _ctx.log_rel = f"logs/{HOST}.log"
        _ran = wc.run_all(_ctx)
        _wc_store.put(_ctx.log_rel)
        print(f"chess lab: this session ran {len(_ran)} units", flush=True)
        CHESS_MD = wc.build_scoreboard(_ctx) + "\n\n" + (
            wc.build_candidate_board(_ctx) if CHESS_CFG.get("candidates", {}).get("enabled") else "")
    mo.md(CHESS_MD[:20000])
    return (CHESS_MD,)


@app.cell
def _(CHESS_MD, LOG_REL, STORE, STUDY, ev, mo, np):
    # ---- REPORT: every result in the bucket next to the published numbers (test, time-aware filtered MRR x100) ------------
    PUBLISHED = {  # as printed in each paper, same splits and protocol
        "FreqDiff (paper)": {"ICEWS14": 50.9, "ICEWS18": 36.9, "ICEWS05-15": 54.7, "GDELT": 25.0},
        "NADEx (paper)": {"ICEWS14": 49.0, "ICEWS18": 36.8, "ICEWS05-15": 52.2, "GDELT": 23.7},
        "CognTKE (paper)": {"ICEWS14": 46.1, "ICEWS18": 35.2, "ICEWS05-15": 53.1},
        "DiffuTKG (paper)": {"ICEWS14": 47.6, "ICEWS18": 35.7, "ICEWS05-15": 49.0, "GDELT": 21.4},
        "TiRGN (paper)": {"ICEWS14": 44.0, "ICEWS18": 33.7, "ICEWS05-15": 50.0, "GDELT": 21.7},
        "best rerun, Gastinger et al. 2024": {"YAGO": 90.9, "WIKI": 82.3},
    }
    _ds = ["ICEWS14", "ICEWS18", "ICEWS05-15", "GDELT", "YAGO", "WIKI"]

    def _ms(vals):
        vals = [100 * v for v in vals if v is not None]
        if not vals:
            return "-"
        return f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f} ({len(vals)})" if len(vals) > 1 else f"{vals[0]:.2f} (1)"

    def _get(rel, *keys):
        r = STORE.read_json(rel)
        for k in keys:
            if not isinstance(r, dict) or k not in r:
                return None
            r = r[k]
        return r

    _rows = {
        "closure learner (ours)": {n: _ms([_get(f"closure/results/ours_{n}_seed{s}.json", "results", "test", "full", "MRR")
                                           for s in STUDY["closure_seeds"]]) for n in _ds},
        "ours, 4-seed ensemble + newcomer layer": {n: (lambda v: "-" if v is None else f"{100 * v:.2f}")(
            _get(f"ensemble/results/ensemble_{n}.json", "final", "test")) for n in _ds},
        "FreqDiff, reproduced": {n: _ms([_get(f"freqdiff/results/freqdiff_{n}_seed{s}.json", "test", "MRR")
                                         for s in STUDY["freqdiff_seeds"]]) for n in _ds},
        "NADEx, reproduced (README flags)": {n: _ms([_get(f"nadex/results/nadex_{n}_seed{s}.json", "test", "MRR")
                                                     for s in STUDY["nadex_seeds"]]) for n in _ds},
        "CognTKE, reproduced (ties half)": {n: _ms([_get(f"cogntke/results/cogntke_{n}_seed{s}.json", "ties_half", "test", "MRR")
                                                    for nn, s in STUDY["cogntke_units"] if nn == n]) for n in _ds},
    }
    for _k, _v in PUBLISHED.items():
        _rows[_k] = {n: (f"{_v[n]:.1f}" if n in _v else "-") for n in _ds}
    _main = ["| method | " + " | ".join(_ds) + " |", "|---|" + "---|" * len(_ds)]
    _main += [f"| {k} | " + " | ".join(v[n] for n in _ds) + " |" for k, v in _rows.items()]

    _arb = ["| dataset | ours | FreqDiff | expert arbiter | two-model oracle |", "|---|---|---|---|---|"]
    for _n in STUDY["arbiter_datasets"]:
        _r = STORE.read_json(f"arbiter/results/blend_{_n}.json")
        if _r:
            _arb.append(f"| {_n} | {100 * _r['test']['ours']:.2f} | {100 * _r['test']['freqdiff']:.2f} | "
                        f"{100 * _r['test']['blend']:.2f} | {100 * _r['oracle']:.2f} |")

    _short = [_n.split()[0] for _k, _n in ev.WITNESS_LEVELS]
    _wit = ["| dataset | " + " | ".join(_short) + " |", "|---|" + "---|" * len(_short)]
    _wm = ["| dataset | model | " + " | ".join(_short) + " |", "|---|---|" + "---|" * len(_short)]
    for _n in STUDY["witness_datasets"]:
        _r = STORE.read_json(f"witness/results/witness_{_n}.json")
        if not _r:
            continue
        _wit.append(f"| {_n} | " + " | ".join(f"{100 * _v:.1f}%" for _v in _r["share"].values()) + " |")
        for _a, _lv in (_r.get("models") or {}).items():
            _wm.append(f"| {_n} | {_a} | " + " | ".join("-" if _v["MRR"] is None else f"{100 * _v['MRR']:.1f}"
                                                        for _v in _lv.values()) + " |")

    _arms = ["full", "no_neural", "no_graph_cell", "no_name_cells", "no_two_hop", "no_rule_cells", "no_popularity",
             "cells_only_recurrency", "neural_only"]
    _abl = ["| dataset | " + " | ".join(_arms) + " |", "|---|" + "---|" * len(_arms)]
    for _n in STUDY["ablation_datasets"]:
        _r = STORE.read_json(f"ablation/results/{_n}.json")
        if _r:
            _t = _r["results"]["test"]
            _abl.append(f"| {_n} | " + " | ".join(f"{100 * _t[a]['MRR']:.2f}" if a in _t else "-" for a in _arms) + " |")

    REPORT = ("# Witness levels and the closure learner: all results (test, time-aware filtered MRR x100)\n\n"
              "## Main table (mean ± sd over seeds, number of seeds in brackets)\n\n" + "\n".join(_main)
              + "\n\n## Expert arbiter (closure learner seed 0 + FreqDiff seed 2026)\n\n" + "\n".join(_arb)
              + "\n\n## Share of test questions per witness level\n\n" + "\n".join(_wit)
              + "\n\n## Test MRR per witness level\n\n" + "\n".join(_wm)
              + "\n\n## Ablations (one arbiter per arm, same candidates)\n\n" + "\n".join(_abl)
              + "\n\n## Chess lab\n\nThe scoreboard is in `chess/reports/SCOREBOARD.md`.\n")
    ev.atomic_write_bytes(STORE._lpath("report/REPORT.md"), REPORT.encode())
    if not STORE.put("report/REPORT.md"):
        raise RuntimeError("upload of report/REPORT.md failed")
    STORE.put(LOG_REL)
    mo.md(REPORT)
    return (REPORT,)


if __name__ == "__main__":
    app.run()
'''

nb = (HEADER + INTRO + CELLS).replace("\\'\\'\\'", "'''")
assert nb.count("__LIB_EV__") == 1 and nb.count("__LIB_WC__") == 1
nb = nb.replace("__LIB_EV__", LIB_EV).replace("__LIB_WC__", LIB_WC)
ast.parse(nb)
open(os.path.join(NB, "../not_in_paper/notebooks/icml2027_full_molab.py"), "w").write(nb.replace("__TOKEN__", TOKEN))
print("notebook:", len(nb.splitlines()), "lines")
