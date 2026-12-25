"""Assembles the single molab notebook from the tested library modules."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["lib_core.py", "lib_stats.py", "lib_chess.py", "lib_env.py", "lib_chem.py", "lib_models.py", "lib_domains.py",
         "lib_units.py", "lib_analysis.py", "lib_report.py", "lib_candidates.py", "lib_closure.py"]
OUT = sys.argv[1]

lib = "\n\n".join(open(os.path.join(HERE, f)).read().rstrip() + "\n" for f in ORDER)
assert "'''" not in lib, "library must not contain triple single quotes"
assert not lib.endswith("\\")

HEADER = r'''# /// script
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
    LIB_SRC = r\'\'\'
__LIB__
\'\'\'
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
'''

nb = HEADER.replace("\\'\\'\\'", "'''").replace("__LIB__", lib.replace("\\", "\\\\") if False else lib)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    f.write(nb)
print("wrote", OUT, len(nb.splitlines()), "lines")
