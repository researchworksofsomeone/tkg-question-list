"""Assembles the event-forecasting molab notebook from lib_core.py (bucket, claims, downloads) and lib_events.py."""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "not_in_paper", "notebooks", "chess_src", "lib_core.py")
OUT = sys.argv[1]
lib = open(CORE).read().rstrip() + "\n\n\n" + open(os.path.join(HERE, "lib_events.py")).read().rstrip() + "\n\n\n" + open(os.path.join(HERE, "lib_regcn.py")).read().rstrip() + "\n"
assert "'''" not in lib


def indent(src, n=4):
    return "\n".join((" " * n + l) if l.strip() else "" for l in src.splitlines())


NB = r'''# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "numpy",
#     "scipy",
#     "lightgbm",
#     "huggingface_hub>=1.5",
# ]
# ///
# Closure cells for real-world event forecasting (ICEWS14, ICEWS18, ICEWS05-15, GDELT, YAGO, WIKI).
# One notebook, no buttons. Every result goes to your Hugging Face Storage Bucket. torch with CUDA is used for the
# neural cell (molab GPU machines have it).

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Closure cells for real-world event forecasting

    **Task.** Temporal knowledge graph forecasting: given everything that happened before day *t*, answer
    questions (subject, relation, ?, *t*), e.g. (Police (Nigeria), Arrest, ?, 2018-10-03). Six standard benchmarks:
    ICEWS14, ICEWS18, ICEWS05-15 (world news events), GDELT (news events every 15 minutes), YAGO and WIKI
    (encyclopaedic facts by year). Metric: time-aware filtered MRR and Hits@1/3/10, the protocol of the published
    tables we compare with.

    **Method.** Each candidate answer is described by *cells*, small exact statistics of the past (rule cells, repeat
    cells, two-hop cells, time-local popularity, name-quotient cells built from the entity's country and role) plus
    two *neural cells* trained on GPU (a ComplEx embedding and a recurrent graph forecaster of the RE-GCN design). A
    learned arbiter (LambdaRank) decides how much to trust each cell. The neural cells are trained only on facts before
    the time T0 from which the arbiter learns, so the arbiter never learns to trust a model that has memorised the
    answers (this leak was caught in testing); they are refitted on all training facts before valid/test are scored.

    **Arms.** `full`, and ablations that switch off one family of cells each: `no_neural`, `no_graph_cell`, `no_name_cells`,
    `no_two_hop`, `no_rule_cells`, `no_popularity`, `cells_only_recurrency`, `neural_only`. Every arm sees the same
    candidates. Results are split by slice: question about a triple seen before, a pair seen under another relation,
    a pair never seen together, or a subject with no history.

    **How to run.** Set HF_BUCKET and HF_TOKEN in the environment; just run the
    notebook top to bottom. There are no buttons and no time limit. It checks the bucket first and stops if
    it cannot write there. Each dataset is one unit: finished units are never repeated, and if you open this same
    notebook on several machines each one takes a dataset nobody else is running.

    **After a crash.** Inside each dataset every phase is checkpointed to the bucket every 10 minutes (both neural
    cells with their optimizer and random states, the arbiter's training rows, each fitted arbiter, the scoring
    stream). Run the notebook again and it continues from the last save; tested by killing a run 34 times, the result
    was identical to an uninterrupted run.

    **Time (estimate from CPU measurements, not measured on GPU).** ICEWS14 about 1 h, ICEWS18 about 3 h,
    ICEWS05-15 about 3 h, YAGO about 1.5 h, WIKI about 4 h, GDELT about 10-12 h: about 22-25 h on one machine.
    The log prints the measured time of every phase.

    **Where results go.** `hf://buckets/<bucket>/closure_events/`: `results/<dataset>.json` (all numbers, timings,
    config), `arrays/<dataset>.npz` (per-question reciprocal ranks and slices, for later tests), `reports/REPORT.md`
    (the comparison table), `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP -----------------------------------------------------------------------------------------------
    import os, sys, subprocess, importlib
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for _pkg in ("lightgbm",):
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
    # ---- LIBRARY (bucket, claims, downloads, closure cells) ------------------------------------------------------
    import types as _types
    ev = _types.ModuleType("ev")
    exec(compile(LIB_SRC, "ev_lib", "exec"), ev.__dict__)
    return (ev,)


@app.cell
def _(SMOKE, os):
    # ---- CONFIG (fixed before seeing any test result; no tuning on test) -------------------------------------------
    CFG = dict(
        datasets=["ICEWS14", "ICEWS18", "ICEWS05-15", "YAGO", "WIKI", "GDELT"],
        prefix="closure_events",
        seed=0,
        lam=0.03,                     # recency decay of rule cells, per time step
        window=7,                     # time steps for the popularity cells
        hist_cap=5000,                # most recent events of a subject that the cells read
        hop_k=30,                     # partners and partner events read by the two-hop cell
        n_cand=300,                   # candidates per question (plus every object seen with the subject)
        ranker_train_quantile=0.75,   # T0: neural cell trained before it, arbiter learns from questions after it
        conf_queries=60000,
        ranker_queries=20000,
        trees=400,
        ranker_seeds=3,
        multi_seed_arms=["full", "no_neural"],
        neural=True,
        neural_refit=True,            # refit the neural cell on all training facts before scoring valid/test
        dim=500,
        epochs=100,
        graph=True,                   # recurrent graph forecaster as a second neural cell (RE-GCN design, plain PyTorch)
        graph_dim=200,
        graph_k=3,
        graph_epochs=30,
        graph_refit_epochs=10,
        ckpt_every_min=10,            # checkpoints inside a dataset: at most this many minutes are redone after a stop
    )
    if SMOKE:
        CFG.update(datasets=["ICEWS14"], prefix="closure_events_smoke", ranker_queries=2000, conf_queries=5000,
                   trees=50, ranker_seeds=2, dim=32, epochs=2, graph_dim=32, graph_epochs=1, graph_refit_epochs=1,
                   ckpt_every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
    return (CFG,)


@app.cell
def _(CFG, ev, os):
    # ---- BUCKET: credentials, probe (stops here if results could not be saved) ------------------------------------
    import socket
    WORK = os.path.abspath(os.environ.get("EV_WORK", "ev_work"))
    os.makedirs(WORK, exist_ok=True)
    HOST = f"{socket.gethostname()}-{os.getpid()}"
    _local = os.environ.get("EV_LOCAL_BUCKET")   # a folder to use instead of a bucket
    # Settings you supply: HF_BUCKET (owner/name of a Hugging Face storage bucket you can write to) and HF_TOKEN. Or set the
    # *_LOCAL_BUCKET variable below to a folder; then nothing is uploaded and no account is needed.
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    _b, _t, _src = ev.find_credentials(WORK, os.getcwd())
    STORE = ev.Store(WORK, _b, _t, prefix=CFG["prefix"], local_dir=_local)
    ev.set_logfile(os.path.join(WORK, "logs", f"{HOST}.log"))
    _ok, _msg = STORE.probe(HOST)
    ev.log(f"bucket {'(test folder)' if _local else _b} from {_src}: {'OK' if _ok else 'FAILED'} - {_msg}")
    if not _ok:
        raise RuntimeError("The Hugging Face bucket is not writable, so results would be lost. Set HF_BUCKET and "
                           "HF_TOKEN (molab secrets) or put hf.json next to the notebook, then run again. " + _msg)
    CLAIMS = ev.Claims(STORE, HOST)
    return CLAIMS, HOST, STORE, WORK


@app.cell
def _(STORE, WORK, ev, os):
    # ---- DATA: one public archive, the RE-GCN splits that every compared paper uses --------------------------------
    RAW = ev.fetch_data(os.path.join(WORK, "data"), ev.download, ev.log)
    for _name in ("ICEWS14", "ICEWS18", "ICEWS05-15", "GDELT", "YAGO", "WIKI"):
        _src, _folder, _ = ev.DATASETS[_name]
        _p = os.path.join(RAW, _folder, "test.txt")
        ev.log(f"  {_name}: {'ok' if os.path.exists(_p) else 'MISSING'}")
    return (RAW,)


@app.cell
def _(CFG, CLAIMS, DEVICE, HOST, RAW, STORE, ev, np, os):
    # ---- RUN: one unit per dataset; skips finished ones, takes over abandoned ones ----------------------------------
    import traceback, gc
    DONE = {}
    for _name in CFG["datasets"]:
        _rel = f"results/{_name}.json"
        _prev = STORE.read_json(_rel)
        if _prev and _prev.get("cfg", {}).get("dim") == CFG["dim"] and "error" not in _prev:
            ev.log(f"{_name}: already done, skipped"); DONE[_name] = _prev; continue
        if not CLAIMS.try_claim(_name, 1):
            ev.log(f"{_name}: another machine is running it, skipped"); continue
        try:
            ev.log(f"{_name}: start on {HOST}")
            _D = ev.load_dataset(RAW, _name)
            _cfg = dict(CFG); _cfg.pop("datasets"); _every = _cfg.pop("ckpt_every_min")
            _ck = ev.PhaseCkpt(STORE, _name, _cfg, every_min=_every, log=ev.log)
            _sum, _arr = ev.run_dataset(_D, _cfg, ev.log, device=DEVICE, ck=_ck)
            _sum["host"] = HOST
            _p = os.path.join(STORE.work, "arrays", f"{_name}.npz")
            os.makedirs(os.path.dirname(_p), exist_ok=True)
            np.savez_compressed(_p + ".tmp.npz", **_arr); os.replace(_p + ".tmp.npz", _p)
            STORE.put(f"arrays/{_name}.npz")
            if not STORE.write_json(_rel, _sum):
                raise RuntimeError("upload of the result failed")
            DONE[_name] = _sum
            _f = _sum["results"]["test"]["full"]
            ev.log(f"{_name}: done in {_sum['timing']['total_s'] / 60:.1f} min; test MRR full {_f['MRR']:.4f}")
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
    # ---- REPORT: every dataset in the bucket against the published best -------------------------------------------
    PUBLISHED = {  # time-aware filtered test MRR (x100) as printed in the papers; see notebook #51 for sources
        "ICEWS14": {"TLogic": 42.5, "TiRGN": 44.0, "DiffuTKG": 47.6, "NADEx (2026)": 49.0, "FreqDiff (2026)": 50.9},
        "ICEWS18": {"TLogic": 29.6, "TiRGN": 33.7, "DiffuTKG": 35.7, "NADEx (2026)": 36.8, "FreqDiff (2026)": 36.9},
        "ICEWS05-15": {"TiRGN": 50.0, "CognTKE": 53.1, "NADEx (2026)": 52.2, "FreqDiff (2026)": 54.7},
        "GDELT": {"TiRGN": 21.7, "Recurrency (2024)": 24.5, "NADEx (2026)": 23.7, "FreqDiff (2026)": 25.0},
        "YAGO": {"TiRGN": 88.0, "TLogic": 76.5, "Recurrency (2024)": 90.9},
        "WIKI": {"TiRGN": 81.7, "TLogic": 82.3, "Recurrency (2024)": 81.5},
    }
    _rows = ["| dataset | full | no_neural | no_name_cells | neural_only | best published | gap | new-pair slice (full) |",
             "|---|---|---|---|---|---|---|---|"]
    _res = {n: (DONE.get(n) or STORE.read_json(f"results/{n}.json")) for n in CFG["datasets"]}
    for _n, _r in _res.items():
        if not _r:
            _rows.append(f"| {_n} | not run yet | | | | | | |"); continue
        _t = _r["results"]["test"]
        _best = max(PUBLISHED[_n].items(), key=lambda kv: kv[1])
        _g = lambda a: f"{100 * _t[a]['MRR']:.2f}" if a in _t else "-"
        _ci = _t["full"].get("MRR_CI95", [float("nan")] * 2)
        _np = _t["full"].get("slices", {}).get("unseen_pair", {})
        _rows.append(f"| {_n} | {_g('full')} [{100 * _ci[0]:.1f}, {100 * _ci[1]:.1f}] | {_g('no_neural')} | {_g('no_name_cells')} | "
                     f"{_g('neural_only')} | {_best[1]:.1f} ({_best[0]}) | {100 * _t['full']['MRR'] - _best[1]:+.2f} | "
                     f"{100 * _np.get('MRR', float('nan')):.2f} ({100 * _np.get('share', float('nan')):.0f}% of questions) |")
    REPORT = "# Closure cells: event forecasting results (test, time-aware filtered MRR x100)\n\n" + "\n".join(_rows)
    _p = STORE._lpath("reports/REPORT.md")
    ev.atomic_write_bytes(_p, REPORT.encode())
    STORE.put("reports/REPORT.md")
    mo.md(REPORT)
    return


if __name__ == "__main__":
    app.run()
'''

# the library is inlined as a string literal in its own cell
lib_cell = "@app.cell\ndef _():\n    # ---- LIBRARY (bucket, claims, downloads, closure cells) ------------------------------------------------------\n"
NB = NB.replace("""@app.cell
def _():
    # ---- LIBRARY (bucket, claims, downloads, closure cells) ------------------------------------------------------
    import types as _types""", "@app.cell\ndef _():\n    # ---- LIBRARY (bucket, claims, downloads, closure cells) ------------------------------------------------------\n    LIB_SRC = r'''\n" + lib + "'''\n    import types as _types")
open(OUT, "w").write(NB)
print("written", OUT, len(NB.splitlines()), "lines")
