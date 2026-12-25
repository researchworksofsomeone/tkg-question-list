"""Assembles closure_seeds_molab.py: our closure learner (cross-fitted, same config as the experts notebook) re-run
with seeds 1-3 on ICEWS14 / ICEWS18 / ICEWS05-15, to report mean and sd. Derived from build_experts_nb.py."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
src = open(os.path.join(HERE, "build_experts_nb.py")).read()
tmp = os.path.join(HERE, "_experts_tmp2.py")
sys.argv = ["x", tmp]
exec(compile(src, "b", "exec"), {"__file__": os.path.join(HERE, "build_experts_nb.py")})
nb = open(tmp).read(); os.remove(tmp)

def cut(text, start, end, new):
    i, j = text.index(start), text.index(end)
    return text[:i] + new + text[j:]

MD = '''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Closure learner seed study: ICEWS14, ICEWS18, ICEWS05-15

    **Why.** Our test MRR (47.46 / 35.22 / 53.34) comes from one seed (seed 0, in `closure_experts/`). FreqDiff was
    re-run with four seeds (sd at most 0.29). This notebook re-runs our closure learner, unchanged, with seeds 1, 2 and
    3, so the paper reports mean and sd for both methods.

    **What runs.** For each (dataset, seed): the cross-fitted closure learner with exactly the experts-notebook
    configuration; only the seed changes (it drives the neural cells, the graph cell, the samplers and the ranker).
    Checkpoints go to the bucket inside each run, so a crash resumes from the last save. Finished runs are skipped.
    No retries: if anything fails, the notebook stops at once with the full error.

    **Results.** `hf://buckets/<bucket>/closure_seeds/`: `results/*.json`, `reports/REPORT.md`, `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP'''
nb = cut(nb, "@app.cell(hide_code=True)\ndef _(mo):\n    mo.md(r\"\"\"\n    # Expert arbiter", "@app.cell\ndef _():\n    # ---- SETUP", "")
nb = nb.replace("@app.cell\ndef _():\n    # ---- SETUP", MD, 1)

nb = nb.replace('''        datasets=["ICEWS14", "ICEWS18", "ICEWS05-15"],
        prefix="closure_experts",''', '''        datasets=["ICEWS14", "ICEWS18", "ICEWS05-15"], seeds=[1, 2, 3],
        prefix="closure_seeds",''')
nb = nb.replace('''        CFG.update(datasets=["ICEWS14"], prefix="closure_experts_smoke",''',
                '''        CFG.update(datasets=["ICEWS14"], seeds=[1], prefix="closure_seeds_smoke",''')
assert 'prefix="closure_seeds"' in nb and 'closure_seeds_smoke' in nb

RUN = '''@app.cell
def _(CFG, CLAIMS, DEVICE, HOST, RAW, STORE, ev):
    # ---- RUN: closure learner per (dataset, seed); finished runs are skipped; no retries -------------------------
    import traceback, gc, time
    DONE = {}
    _units = [(_n, _s) for _n in CFG["datasets"] for _s in CFG["seeds"]]
    while True:
        _waiting = []
        for _name, _seed in _units:
            _unit = f"{_name}_seed{_seed}"
            if _unit in DONE:
                continue
            if STORE.read_json(f"results/closure_{_unit}.json"):
                ev.log(f"{_unit}: already done, skipped"); DONE[_unit] = True; continue
            if not CLAIMS.try_claim(_unit, 1):
                _c = CLAIMS.holder(_unit) or {}
                _age = (time.time() - _c.get("t_beat", time.time())) / 60
                ev.log(f"{_unit}: claimed by {_c.get('host', '?')} (last heartbeat {_age:.0f} min ago). If that machine "
                       f"or kernel has stopped, this one takes it over after {CLAIMS.stale / 60:.0f} min of silence.")
                _waiting.append(_unit); continue
            try:
                ev.log(f"{_unit}: start on {HOST}")
                _D = ev.load_dataset(RAW, _name)
                _cfg = dict(CFG); _cfg.pop("datasets"); _cfg.pop("prefix"); _cfg.pop("seeds")
                _every = _cfg.pop("ckpt_every_min"); _cfg["seed"] = _seed
                _ck = ev.PhaseCkpt(STORE, _unit, _cfg, every_min=_every, log=ev.log)
                _sum, _arr = ev.run_dataset(_D, _cfg, ev.log, device=DEVICE, ck=_ck)
                _sum.update(host=HOST, dataset=_name, seed=_seed)
                if not STORE.write_json(f"results/closure_{_unit}.json", _sum):
                    raise RuntimeError("upload of the result failed")
                DONE[_unit] = True
                ev.log(f"{_unit}: test MRR {_sum['results']['test']['full']['MRR']:.4f}")
                del _arr, _D
            except Exception as _e:  # noqa: BLE001
                _tb = traceback.format_exc()
                STORE.write_json(f"results/{_unit}.error.json", dict(error=f"{type(_e).__name__}: {_e}", traceback=_tb, host=HOST))
                ev.log(f"{_unit}: FAILED: {type(_e).__name__}: {_e}\\\\n{_tb}")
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
    # ---- REPORT: per-seed test MRR, mean and sd, with seed 0 from closure_experts ----------------------------------
    SEED0 = {"ICEWS14": 47.46, "ICEWS18": 35.22, "ICEWS05-15": 53.34}          # closure_experts run, seed 0
    FREQDIFF = {"ICEWS14": (44.00, 0.29), "ICEWS18": (33.00, 0.11), "ICEWS05-15": (48.28, 0.11)}   # 4 seeds, freqdiff_seeds
    PAPER = {"ICEWS14": 50.9, "ICEWS18": 36.9, "ICEWS05-15": 54.7}
    _rows = ["| dataset | seed 0 | " + " | ".join(f"seed {s}" for s in CFG["seeds"])
             + " | ours mean | sd | FreqDiff reproduced | FreqDiff paper |",
             "|---|---|" + "---|" * len(CFG["seeds"]) + "---|---|---|---|"]
    for _n in CFG["datasets"]:
        _v, _cells = [SEED0[_n]], []
        for _s in CFG["seeds"]:
            _r = STORE.read_json(f"results/closure_{_n}_seed{_s}.json")
            if _r:
                _v.append(100 * _r["results"]["test"]["full"]["MRR"]); _cells.append(f"{_v[-1]:.2f}")
            else:
                _cells.append("not run yet")
        _sd = float(np.std(_v, ddof=1)) if len(_v) > 1 else float("nan")
        _rows.append(f"| {_n} | {SEED0[_n]:.2f} | " + " | ".join(_cells) + f" | {np.mean(_v):.2f} | {_sd:.2f} | "
                     f"{FREQDIFF[_n][0]:.2f} ± {FREQDIFF[_n][1]:.2f} | {PAPER[_n]:.1f} |")
    REPORT = "# Closure learner seed study (test, time-aware filtered MRR x100)\\n\\n" + "\\n".join(_rows) + "\\n"
    _p2 = STORE._lpath("reports/REPORT.md")
    ev.atomic_write_bytes(_p2, REPORT.encode())
    STORE.put("reports/REPORT.md")
    mo.md(REPORT)
    return


'''
nb = cut(nb, "@app.cell\ndef _(CFG, CLAIMS, DEVICE, FD, FD_REPO", 'if __name__ == "__main__":', RUN)
# the FreqDiff repo is not needed here
nb = nb.replace('''    _fd_local = os.environ.get("EV_FD_REPO")    # offline test hook only (a local clone)
    FD_REPO = os.path.abspath(_fd_local) if _fd_local else ev.fetch_freqdiff(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    return FD_REPO, RAW, SHIMS''', '''    return (RAW,)''')
nb = nb.replace("    CLAIMS = ev.Claims(STORE, HOST)", "    CLAIMS = ev.Claims(STORE, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = stopped")
nb = nb.replace("# Expert arbiter for event forecasting: our closure learner and FreqDiff (the 2026 state of the art) as two experts,\n# arbitrated per question.",
                "# Closure learner seed study: our method re-run with extra seeds on ICEWS14/18/05-15.")
nb = nb.replace("DUMP_CANDIDATES = True   # the expert arbiter needs every valid/test question's candidates and scores",
                "DUMP_CANDIDATES = False   # not needed here: only the MRR per seed is reported")
assert "DUMP_CANDIDATES = False" in nb
open(OUT, "w").write(nb)
print("written", OUT, len(nb.splitlines()), "lines")
