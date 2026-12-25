"""Assembles wide_seeds_molab.py: our closure learner (closure-seeds configuration) with seeds 0-3 on YAGO, WIKI and
GDELT, and FreqDiff (authors' code, default settings) with seeds 2026, 1, 2, 3 on GDELT. Derived from build_experts_nb.py."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
import json as _json
OUT = sys.argv[1]
SPEC = _json.loads(sys.argv[2]) if len(sys.argv) > 2 else dict(
    prefix="wide_seeds", datasets=["YAGO", "WIKI", "GDELT"], seeds=[0, 1, 2, 3], fd_datasets=["GDELT"], fd_seeds=[2026, 1, 2, 3],
    title="Seed study on YAGO, WIKI and GDELT: our closure learner, and FreqDiff on GDELT", part="")
src = open(os.path.join(HERE, "build_experts_nb.py")).read()
tmp = os.path.join(HERE, "_experts_tmp5.py")
sys.argv = ["x", tmp]
exec(compile(src, "b", "exec"), {"__file__": os.path.join(HERE, "build_experts_nb.py")})
nb = open(tmp).read(); os.remove(tmp)


def cut(text, start, end, new):
    i, j = text.index(start), text.index(end)
    return text[:i] + new + text[j:]


_what = []
if SPEC["datasets"]:
    _what.append(f"our closure learner (the final configuration, as in the ICEWS seed study) with seeds "
                 f"{', '.join(map(str, SPEC['seeds']))} on {', '.join(SPEC['datasets'])}")
if SPEC["fd_datasets"]:
    _what.append(f"FreqDiff (the authors' code, default settings) with seed(s) {', '.join(map(str, SPEC['fd_seeds']))} on "
                 f"{', '.join(SPEC['fd_datasets'])}")
MD = """@app.cell(hide_code=True)
def _(mo):
    mo.md(r\"\"\"
    # """ + SPEC["title"] + """

    """ + SPEC["part"] + """**What runs:** """ + "; and ".join(_what) + """. This notebook is fully independent: it has its own
    bucket folder and shares nothing with the other notebooks, so it can run on its own machine at the same time as them.

    Each run saves checkpoints to the bucket while it trains, so a crash resumes exactly. Finished runs are skipped.
    No retries: if anything fails, the notebook stops at once with the full error.

    **Results.** `hf://buckets/<bucket>/""" + SPEC["prefix"] + """/`: `results/*.json`, `reports/REPORT.md`, `logs/`.
    \"\"\")
    return


@app.cell
def _():
    # ---- SETUP"""
nb = cut(nb, "@app.cell(hide_code=True)\ndef _(mo):\n    mo.md(r\"\"\"\n    # Expert arbiter", "@app.cell\ndef _():\n    # ---- SETUP", "")
nb = nb.replace("@app.cell\ndef _():\n    # ---- SETUP", MD, 1)

_a = '''        datasets=["ICEWS14", "ICEWS18", "ICEWS05-15"],
        prefix="closure_experts",'''
assert _a in nb
nb = nb.replace(_a, '''        datasets=%s, seeds=%s, fd_datasets=%s, fd_seeds=%s,
        prefix="%s",''' % (SPEC["datasets"], SPEC["seeds"], SPEC["fd_datasets"], SPEC["fd_seeds"], SPEC["prefix"]))
_a = '''    FD = dict(n_epochs=100, top_k=500, blend_k=50, every_min=10)'''
assert _a in nb
nb = nb.replace(_a, '''    FD = dict(n_epochs=100, top_k=10, every_min=10)   # authors' default epochs and patience; only the MRR is kept''')
_a = '''        CFG.update(datasets=["ICEWS14"], prefix="closure_experts_smoke",'''
assert _a in nb
_fdsm = 'fd_datasets=["ICEWS14"], fd_seeds=[1]' if SPEC["fd_datasets"] else "fd_datasets=[], fd_seeds=[]"
_dsm = 'datasets=["YAGO"], seeds=[1]' if SPEC["datasets"] else "datasets=[], seeds=[]"
nb = nb.replace(_a, '''        CFG.update(%s, %s, prefix="%s_smoke",''' % (_dsm, _fdsm, SPEC["prefix"]))

RUN = '''@app.cell
def _(CFG, FD_REPO, SHIMS, ev):
    # ---- PREFLIGHT: every file FreqDiff reads, checked before hours of training start --------------------------------
    for _name in CFG["fd_datasets"]:
        ev.freqdiff_preflight(FD_REPO, SHIMS, _name, ev.log)
    PREFLIGHT_OK = True
    return (PREFLIGHT_OK,)


@app.cell
def _(CFG, CLAIMS, DEVICE, FD, FD_REPO, HOST, PREFLIGHT_OK, RAW, SHIMS, STORE, ev, np):
    # ---- RUN: one unit per (model, dataset, seed), ours before FreqDiff; finished units are skipped; no retries ----------------------------
    import traceback, gc, time

    def _ours(name, seed):
        _t0 = time.time()
        _D = ev.load_dataset(RAW, name)
        _cfg = dict(CFG)
        for _k in ("datasets", "prefix", "seeds", "fd_datasets", "fd_seeds"):
            _cfg.pop(_k)
        _every = _cfg.pop("ckpt_every_min"); _cfg["seed"] = seed
        _ck = ev.PhaseCkpt(STORE, f"ours_{name}_seed{seed}", _cfg, every_min=_every, log=ev.log)
        _sum, _arr = ev.run_dataset(_D, _cfg, ev.log, device=DEVICE, ck=_ck)
        _sum.update(host=HOST, dataset=name, seed=seed, wall_h=(time.time() - _t0) / 3600)
        if not STORE.write_json(f"results/ours_{name}_seed{seed}.json", _sum):
            raise RuntimeError("upload of the result failed")
        ev.log(f"ours_{name}_seed{seed}: test MRR {_sum['results']['test']['full']['MRR']:.4f} ({_sum['wall_h']:.1f} h)")

    def _freqdiff(name, seed):
        _t0 = time.time()
        _fck = ev.PhaseCkpt(STORE, f"freqdiff_{name}_seed{seed}", dict(freqdiff=ev.FREQDIFF_COMMIT, seed=seed, **FD),
                            every_min=FD["every_min"], log=ev.log)
        _fd = ev.run_freqdiff(FD_REPO, SHIMS, name, FD["n_epochs"], ev.log, ck=_fck, topk=FD["top_k"],
                              device_gpu=0, every_min=FD["every_min"], extra_argv=("--seed", str(seed)))
        _res = {k: dict(MRR=float(np.mean(1.0 / v["frank"])), hits1=float(np.mean(v["frank"] <= 1)),
                        hits10=float(np.mean(v["frank"] <= 10)), n=int(len(v["frank"]))) for k, v in _fd.items()}
        _res.update(dataset=name, seed=seed, host=HOST, wall_h=(time.time() - _t0) / 3600)
        if not STORE.write_json(f"results/freqdiff_{name}_seed{seed}.json", _res):
            raise RuntimeError("upload of the result failed")
        ev.log(f"freqdiff_{name}_seed{seed}: valid {_res['valid']['MRR']:.4f}  test {_res['test']['MRR']:.4f} ({_res['wall_h']:.1f} h)")

    _units = [("ours", _n, _s) for _n in CFG["datasets"] if _n not in CFG["fd_datasets"] for _s in CFG["seeds"]]
    for _n in CFG["fd_datasets"]:      # alternate FreqDiff and ours on the shared dataset(s)
        for _i in range(max(len(CFG["fd_seeds"]), len(CFG["seeds"]))):
            if _n in CFG["datasets"] and _i < len(CFG["seeds"]):   # ours first: it is the shorter run
                _units.append(("ours", _n, CFG["seeds"][_i]))
            if _i < len(CFG["fd_seeds"]):
                _units.append(("freqdiff", _n, CFG["fd_seeds"][_i]))
    DONE = {}
    while True:
        _waiting = []
        for _kind, _name, _seed in _units:
            _unit = f"{_kind}_{_name}_seed{_seed}"
            if _unit in DONE:
                continue
            if STORE.read_json(f"results/{_unit}.json"):
                ev.log(f"{_unit}: already done, skipped"); DONE[_unit] = True; continue
            if not CLAIMS.try_claim(_unit, 1):
                _c = CLAIMS.holder(_unit) or {}
                _age = (time.time() - _c.get("t_beat", time.time())) / 60
                ev.log(f"{_unit}: claimed by {_c.get('host', '?')} (last heartbeat {_age:.0f} min ago). If that machine "
                       f"or kernel has stopped, this one takes it over after {CLAIMS.stale / 60:.0f} min of silence "
                       f"and resumes it from its last checkpoint.")
                _waiting.append(_unit); continue
            try:
                ev.log(f"{_unit}: start on {HOST}")
                (_ours if _kind == "ours" else _freqdiff)(_name, _seed)
                DONE[_unit] = True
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
    # ---- REPORT -----------------------------------------------------------------------------------------------------
    # Reference numbers, test time-aware filtered MRR x100, same dataset versions (RE-GCN splits):
    REF = {"YAGO": "90.9 (best reproduced, Gastinger et al. 2024)", "WIKI": "82.3 (TLogic, reproduced by Gastinger et al. 2024)",
           "GDELT": "25.0 (FreqDiff paper)"}
    OLD = {"YAGO": 91.91, "WIKI": 83.13, "GDELT": 25.84}   # our earlier single run, older configuration
    def _cell(kind, name, seeds):
        _v = []
        for _s in seeds:
            _r = STORE.read_json(f"results/{kind}_{name}_seed{_s}.json")
            if _r:
                _v.append(100 * (_r["results"]["test"]["full"]["MRR"] if kind == "ours" else _r["test"]["MRR"]))
        if not _v:
            return "not run yet", []
        _sd = f" ± {np.std(_v, ddof=1):.2f}" if len(_v) > 1 else ""
        return f"{np.mean(_v):.2f}{_sd} ({len(_v)} of {len(seeds)} seeds)", _v
    _rows = ["| dataset | ours, final configuration | ours per seed | FreqDiff reproduced | reference | ours, earlier run |",
             "|---|---|---|---|---|---|"]
    for _n in sorted(set(CFG["datasets"]) | set(CFG["fd_datasets"]), key=lambda x: ["YAGO", "WIKI", "GDELT"].index(x) if x in ["YAGO", "WIKI", "GDELT"] else 9):
        _o, _ov = _cell("ours", _n, CFG["seeds"]) if _n in CFG["datasets"] else ("-", [])
        _f, _ = _cell("freqdiff", _n, CFG["fd_seeds"]) if _n in CFG["fd_datasets"] else ("not available", [])
        _rows.append(f"| {_n} | {_o} | {', '.join(f'{x:.2f}' for x in _ov)} | {_f} | {REF.get(_n, '-')} | {OLD.get(_n, '-')} |")
    REPORT = "# @@TITLE@@ (test, time-aware filtered MRR x100)\\n\\n" + "\\n".join(_rows) + "\\n"
    _p2 = STORE._lpath("reports/REPORT.md")
    ev.atomic_write_bytes(_p2, REPORT.encode())
    STORE.put("reports/REPORT.md")
    mo.md(REPORT)
    return


'''
RUN = RUN.replace("@@TITLE@@", SPEC["title"])
if not SPEC["fd_datasets"]:   # no FreqDiff here: no preflight, no repository
    RUN = RUN[RUN.index("@app.cell\ndef _(CFG, CLAIMS"):].replace("FD_REPO, HOST, PREFLIGHT_OK, RAW, SHIMS,", "HOST, RAW,")
nb = cut(nb, "@app.cell\ndef _(CFG, CLAIMS, DEVICE, FD, FD_REPO", 'if __name__ == "__main__":', RUN)
if not SPEC["fd_datasets"]:
    _a = """    _fd_local = os.environ.get("EV_FD_REPO")    # offline test hook only (a local clone)
    FD_REPO = os.path.abspath(_fd_local) if _fd_local else ev.fetch_freqdiff(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    return FD_REPO, RAW, SHIMS"""
    assert _a in nb
    nb = nb.replace(_a, "    return (RAW,)")
nb = nb.replace("    CLAIMS = ev.Claims(STORE, HOST)", "    CLAIMS = ev.Claims(STORE, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = stopped")
nb = nb.replace("# Expert arbiter for event forecasting: our closure learner and FreqDiff (the 2026 state of the art) as two experts,\n# arbitrated per question.",
                "# " + SPEC["title"] + ". Fully independent notebook.")
nb = nb.replace("DUMP_CANDIDATES = True   # the expert arbiter needs every valid/test question's candidates and scores",
                "DUMP_CANDIDATES = False   # not needed here: only the MRR per seed is reported")
assert "DUMP_CANDIDATES = False" in nb and f'prefix="{SPEC['prefix']}"' in nb and "stale_min=15" in nb
open(OUT, "w").write(nb)
print("written", OUT, len(nb.splitlines()), "lines")
