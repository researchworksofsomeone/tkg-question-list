"""Assembles freqdiff_seeds_molab.py: FreqDiff (authors' code, default settings) re-trained with extra seeds on
ICEWS14 / ICEWS18 / ICEWS05-15, to measure whether its published numbers reproduce. Derived from build_experts_nb.py."""
import os, sys, re
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
src = open(os.path.join(HERE, "build_experts_nb.py")).read()
src = src.replace("OUT = sys.argv[1]", "OUT = sys.argv[1]")
ns = {"__file__": os.path.join(HERE, "build_experts_nb.py")}
# run the experts builder into a temp file, then rewrite its cells
tmp = OUT_TMP = os.path.join(HERE, "_experts_tmp.py")
sys.argv = ["x", tmp]
exec(compile(src, "b", "exec"), ns)
nb = open(tmp).read(); os.remove(tmp)

def cut(text, start, end, new):
    i, j = text.index(start), text.index(end)
    return text[:i] + new + text[j:]

MD = '''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # FreqDiff seed study: does the published FreqDiff reproduce?

    **Why.** With the authors' code and default settings, our FreqDiff runs score 44.3 / 33.0 / 48.3 test MRR on
    ICEWS14 / ICEWS18 / ICEWS05-15, against 50.9 / 36.9 / 54.7 in the paper. An audit of their evaluation code found
    no difference in the protocol (time-aware filter, best epoch chosen on valid). This notebook re-trains FreqDiff with
    three more seeds per dataset (seed 2026, the default, is already in `closure_experts/`), so the paper can report
    mean and spread instead of one run.

    **What runs.** For each (dataset, seed): FreqDiff, the authors' code at the pinned commit, default settings,
    early stopping on valid, exact-resume checkpoints in the bucket every 10 minutes. Several machines can run this
    same notebook at once: each (dataset, seed) is claimed by one machine, and finished ones are skipped.

    **Time (measured on the RTX 6000 in the experts run).** ICEWS05-15 about 2.6 min per epoch and 50-70 epochs, so
    about 2-3 h per seed; ICEWS14 and ICEWS18 are smaller. About 15-20 h in total on one machine, or half on two.

    **Results.** `hf://buckets/<bucket>/freqdiff_seeds/`: `results/*.json`, `reports/REPORT.md`, `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP'''
nb = cut(nb, "@app.cell(hide_code=True)\ndef _(mo):\n    mo.md(r\"\"\"\n    # Expert arbiter", "@app.cell\ndef _():\n    # ---- SETUP", "")
nb = nb.replace("@app.cell\ndef _():\n    # ---- SETUP", MD, 1)

CFG_CELL = '''@app.cell
def _(SMOKE, os):
    # ---- CONFIG (fixed in advance; the seeds are not chosen after seeing results) ------------------------------------
    CFG = dict(datasets=["ICEWS14", "ICEWS18", "ICEWS05-15"], seeds=[1, 2, 3], prefix="freqdiff_seeds", seed=0)
    FD = dict(n_epochs=100, top_k=500, every_min=10)   # authors' default epochs and patience
    if SMOKE:
        CFG.update(datasets=["ICEWS14"], seeds=[1], prefix="freqdiff_seeds_smoke")
        FD.update(n_epochs=1, every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
    return CFG, FD


'''
nb = cut(nb, "@app.cell\ndef _(SMOKE, os):\n    # ---- CONFIG", "@app.cell\ndef _(CFG, ev, os):\n    # ---- BUCKET", CFG_CELL)

RUN = '''@app.cell
def _(CFG, CLAIMS, FD, FD_REPO, HOST, SHIMS, STORE, ev, np):
    # ---- RUN: FreqDiff per (dataset, seed); finished units are skipped, a crash resumes from the last checkpoint ----
    import traceback, gc
    import time
    DONE = {}
    _units = [(_n, _s) for _n in CFG["datasets"] for _s in CFG["seeds"]]
    while True:
        _waiting = []
        for _name, _seed in _units:
            _unit = f"{_name}_seed{_seed}"
            if _unit in DONE:
                continue
            if STORE.read_json(f"results/{_unit}.json"):
                ev.log(f"{_unit}: already done, skipped"); DONE[_unit] = True; continue
            if not CLAIMS.try_claim(_unit, 1):
                _c = CLAIMS.holder(_unit) or {}
                _age = (time.time() - _c.get("t_beat", time.time())) / 60
                ev.log(f"{_unit}: claimed by {_c.get('host', '?')} (last heartbeat {_age:.0f} min ago). If that machine "
                       f"or kernel has stopped, this one takes the unit over after {CLAIMS.stale / 60:.0f} min of silence "
                       f"and resumes it from its last checkpoint.")
                _waiting.append(_unit); continue
            try:
                ev.log(f"{_unit}: start on {HOST}")
                _fck = ev.PhaseCkpt(STORE, _unit, dict(freqdiff=ev.FREQDIFF_COMMIT, seed=_seed, **FD),
                                    every_min=FD["every_min"], log=ev.log)
                _fd = ev.run_freqdiff(FD_REPO, SHIMS, _name, FD["n_epochs"], ev.log, ck=_fck, topk=FD["top_k"],
                                      device_gpu=0, every_min=FD["every_min"], extra_argv=("--seed", str(_seed)))
                _res = {k: dict(MRR=float(np.mean(1.0 / v["frank"])), hits1=float(np.mean(v["frank"] <= 1)),
                                hits10=float(np.mean(v["frank"] <= 10)), n=int(len(v["frank"]))) for k, v in _fd.items()}
                _res.update(dataset=_name, seed=_seed, host=HOST)
                if not STORE.write_json(f"results/{_unit}.json", _res):
                    raise RuntimeError("upload of the result failed")
                DONE[_unit] = True
                ev.log(f"{_unit}: valid {_res['valid']['MRR']:.4f}  test {_res['test']['MRR']:.4f}")
                del _fd
            except Exception as _e:  # noqa: BLE001
                _tb = traceback.format_exc()
                STORE.write_json(f"results/{_unit}.error.json", dict(error=f"{type(_e).__name__}: {_e}", traceback=_tb, host=HOST))
                ev.log(f"{_unit}: FAILED: {type(_e).__name__}: {_e}\\n{_tb}")
                CLAIMS.release(_unit); STORE.put(f"logs/{HOST}.log")
                raise RuntimeError(f"{_unit} failed: {type(_e).__name__}: {_e}. The notebook stopped here; nothing else ran.") from None
            finally:
                CLAIMS.release(_unit)
                STORE.put(f"logs/{HOST}.log")
                gc.collect()
        if not _waiting:
            break
        ev.log(f"waiting for {_waiting} (held by a claim); checking again in 5 min")
        time.sleep(300)
    return (DONE,)


@app.cell
def _(CFG, DONE, STORE, ev, mo, np):
    # ---- REPORT: per-seed test MRR, mean and standard deviation, with the default-seed run from closure_experts ----
    PUBLISHED_FREQDIFF = {"ICEWS14": 50.9, "ICEWS18": 36.9, "ICEWS05-15": 54.7}
    DEFAULT_SEED_RUN = {"ICEWS14": 44.26, "ICEWS18": 33.00, "ICEWS05-15": 48.29}   # seed 2026, closure_experts run
    _rows = ["| dataset | seed 2026 | " + " | ".join(f"seed {s}" for s in CFG["seeds"]) + " | mean | sd | paper | paper - mean |",
             "|---|---|" + "---|" * len(CFG["seeds"]) + "---|---|---|---|"]
    for _n in CFG["datasets"]:
        _v = [DEFAULT_SEED_RUN[_n]]
        _cells = []
        for _s in CFG["seeds"]:
            _r = STORE.read_json(f"results/{_n}_seed{_s}.json")
            if _r:
                _v.append(100 * _r["test"]["MRR"]); _cells.append(f"{_v[-1]:.2f}")
            else:
                _cells.append("not run yet")
        _m, _sd = float(np.mean(_v)), float(np.std(_v, ddof=1)) if len(_v) > 1 else float("nan")
        _rows.append(f"| {_n} | {DEFAULT_SEED_RUN[_n]:.2f} | " + " | ".join(_cells)
                     + f" | {_m:.2f} | {_sd:.2f} | {PUBLISHED_FREQDIFF[_n]:.1f} | {PUBLISHED_FREQDIFF[_n] - _m:+.2f} |")
    REPORT = "# FreqDiff seed study (test, time-aware filtered MRR x100)\\n\\n" + "\\n".join(_rows) + "\\n"
    _p2 = STORE._lpath("reports/REPORT.md")
    ev.atomic_write_bytes(_p2, REPORT.encode())
    STORE.put("reports/REPORT.md")
    mo.md(REPORT)
    return


'''
nb = cut(nb, "@app.cell\ndef _(CFG, CLAIMS, DEVICE, FD, FD_REPO", 'if __name__ == "__main__":', RUN)
nb = nb.replace("# Expert arbiter for event forecasting: our closure learner and FreqDiff (the 2026 state of the art) as two experts,\n# arbitrated per question.",
                "# FreqDiff seed study: the authors' code re-trained with extra seeds, to test whether its published numbers reproduce.")
assert "    CLAIMS = ev.Claims(STORE, HOST)" in nb
nb = nb.replace("    CLAIMS = ev.Claims(STORE, HOST)", "    CLAIMS = ev.Claims(STORE, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = stopped")
_pf = """

@app.cell
def _(CFG, FD_REPO, SHIMS, ev):
    # ---- PREFLIGHT: every file FreqDiff reads, checked for all datasets before hours of training start --------------
    for _name in CFG["datasets"]:
        ev.freqdiff_preflight(FD_REPO, SHIMS, _name, ev.log)
    PREFLIGHT_OK = True
    return (PREFLIGHT_OK,)
"""
_a = "    SHIMS = ev.write_shims(WORK)\n    return FD_REPO, RAW, SHIMS\n"
assert nb.count(_a) == 1
nb = nb.replace(_a, _a + _pf)
nb = nb.replace("def _(CFG, CLAIMS, FD, FD_REPO, HOST, SHIMS, STORE, ev, np):", "def _(CFG, CLAIMS, FD, FD_REPO, HOST, PREFLIGHT_OK, SHIMS, STORE, ev, np):")
open(OUT, "w").write(nb)
print("written", OUT, len(nb.splitlines()), "lines")
