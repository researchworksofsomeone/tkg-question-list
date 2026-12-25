"""Assembles closure_ensemble_molab.py: our closure learner re-run with seeds 1-3 WITH candidate dumps on ICEWS14 /
ICEWS18 / ICEWS05-15, then the 4-seed ensemble (seed 0 dumps come from closure_experts) and the newcomer layer.
Derived from build_experts_nb.py, like the seeds notebooks."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
src = open(os.path.join(HERE, "build_experts_nb.py")).read()
_old = 'open(os.path.join(HERE, "lib_blend.py")).read()]'
assert _old in src
src = src.replace(_old, 'open(os.path.join(HERE, "lib_blend.py")).read(), open(os.path.join(HERE, "lib_witness.py")).read(), '
                        'open(os.path.join(HERE, "lib_ens.py")).read()]')
tmp = os.path.join(HERE, "_experts_tmp4.py")
sys.argv = ["x", tmp]
exec(compile(src, "b", "exec"), {"__file__": os.path.join(HERE, "build_experts_nb.py")})
nb = open(tmp).read(); os.remove(tmp)


def cut(text, start, end, new):
    i, j = text.index(start), text.index(end)
    return text[:i] + new + text[j:]


MD = '''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Closure learner: 4-seed ensemble and newcomer layer, on ICEWS14, ICEWS18, ICEWS05-15

    **Why.** Our 4 seeds agree to within 0.14 MRR on average, but they can still disagree on individual questions.
    Averaging their scores (a seed ensemble) removes that per-question noise. Separately, our candidate generator
    almost never proposes an entity that has never appeared before the query time, so those questions (1 to 2% of
    test) score 0. The newcomer layer adds those entities to the ranking.

    **What runs.**
    1. *Seeds 1, 2, 3 per dataset (GPU).* Exactly the closure-seeds configuration, now saving every valid and test
       question's candidates and scores. Seed 0's dumps are read from the finished `closure_experts` run. Training
       checkpoints go to the bucket during each run, so a crash resumes. Finished runs are skipped.
    2. *Ensemble per dataset (CPU, minutes).* This runs once all four seeds are in. Two ways of combining the seeds
       (mean z-score, mean log-rank) are compared on **valid**. The newcomer layer's two numbers are also chosen on
       valid, and the layer is switched off if valid says it does not help. Test is scored once. Per-question results
       and the witness level of every test question are saved.

    No retries: if anything fails, the notebook stops at once with the full error.

    **Time.** Step 1 is the same work as the closure seeds notebook (9 runs). Step 2 takes a few minutes per dataset.

    **Results.** `hf://buckets/<bucket>/closure_ensemble/`: `results/*.json`, `arrays/`, `reports/REPORT.md`, `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP'''
nb = cut(nb, "@app.cell(hide_code=True)\ndef _(mo):\n    mo.md(r\"\"\"\n    # Expert arbiter", "@app.cell\ndef _():\n    # ---- SETUP", "")
nb = nb.replace("@app.cell\ndef _():\n    # ---- SETUP", MD, 1)

_a = '''        datasets=["ICEWS14", "ICEWS18", "ICEWS05-15"],
        prefix="closure_experts",'''
assert _a in nb
nb = nb.replace(_a, '''        datasets=["ICEWS14", "ICEWS18", "ICEWS05-15"], seeds=[1, 2, 3],
        prefix="closure_ensemble", experts_prefix="closure_experts",   # seed 0 dumps: closure_experts/cands/<dataset>.pkl''')
_a = '''        CFG.update(datasets=["ICEWS14"], prefix="closure_experts_smoke",'''
assert _a in nb
nb = nb.replace(_a, '''        CFG.update(datasets=["ICEWS14"], seeds=[1], prefix="closure_ensemble_smoke", experts_prefix="closure_experts_smoke",''')

RUN = '''@app.cell
def _(CFG, CLAIMS, DEVICE, HOST, RAW, STORE, WORK, ev, np, os):
    # ---- RUN: (1) closure learner per (dataset, seed) with dumps; (2) the ensemble once a dataset's seeds are all in --
    import traceback, gc, time, pickle
    _lb = os.environ.get("EV_LOCAL_BUCKET")   # offline test hook only
    IN = ev.Store(os.path.join(WORK, "in_experts"), STORE.bucket, STORE.token, prefix=CFG["experts_prefix"],
                  local_dir=os.path.abspath(_lb) if _lb else None)

    def _save_pickle(rel, obj):
        _p = STORE._lpath(rel); os.makedirs(os.path.dirname(_p), exist_ok=True)
        with open(_p + ".tmp", "wb") as _f:
            pickle.dump(obj, _f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(_p + ".tmp", _p)
        if not STORE.put(rel):
            raise RuntimeError(f"upload of {rel} failed")

    def _load_pickle(store, rel):
        if not store.get(rel):
            raise FileNotFoundError(f"{store.prefix}/{rel} is not in the bucket")
        with open(store._lpath(rel), "rb") as _f:
            return pickle.load(_f)

    def _seed_unit(name, seed):
        _D = ev.load_dataset(RAW, name)
        _cfg = dict(CFG)
        for _k in ("datasets", "prefix", "seeds", "experts_prefix"):
            _cfg.pop(_k)
        _every = _cfg.pop("ckpt_every_min"); _cfg["seed"] = seed
        _ck = ev.PhaseCkpt(STORE, f"{name}_seed{seed}", _cfg, every_min=_every, log=ev.log)
        _sum, _arr = ev.run_dataset(_D, _cfg, ev.log, device=DEVICE, ck=_ck)
        _cands = {k: _arr.pop(k) for k in list(_arr) if k.endswith(("_cand", "_cand_score"))}
        if set(_cands) != {"valid_cand", "valid_cand_score", "test_cand", "test_cand_score"}:
            raise RuntimeError(f"candidate dumps missing: got {sorted(_cands)}")
        _save_pickle(f"cands/{name}_seed{seed}.pkl", _cands)
        _sum.update(host=HOST, dataset=name, seed=seed)
        if not STORE.write_json(f"results/closure_{name}_seed{seed}.json", _sum):
            raise RuntimeError("upload of the result failed")
        ev.log(f"{name}_seed{seed}: test MRR {_sum['results']['test']['full']['MRR']:.4f}")

    def _ensemble_unit(name):
        _D = ev.load_dataset(RAW, name)
        _dumps = [_load_pickle(IN, f"cands/{name}.pkl")]   # seed 0, closure_experts run
        for _s in CFG["seeds"]:
            _dumps.append(_load_pickle(STORE, f"cands/{name}_seed{_s}.pkl"))
        _grp = ev.name_quotients(_D["names"], _D["name"])[0]
        ev.log(f"{name}: ensemble of {len(_dumps)} seeds")
        _sum, _arr = ev.seed_ensemble(_D, _dumps, _grp, ev.log)
        del _dumps
        _M = ev.EventCells(_D)
        _lev = ev.witness_levels(_M, _arr["test_q"], ev.log)
        _arr["test_witness"] = _lev
        _sum["by_witness_test"] = {}
        for _k, _n in ev.WITNESS_LEVELS:
            _m = _lev == _k
            _sum["by_witness_test"][_n] = dict(
                n=int(_m.sum()), **{_a: (float(_arr[f"test_{_a}"][_m].mean()) if _m.any() else None)
                                    for _a in ["seed0"] + [f"seed{i + 1}" for i in range(len(CFG["seeds"]))]
                                    + [_sum["combination"], "final"]})
        _single = [_sum["test"][f"seed{i}"] for i in range(len(CFG["seeds"]) + 1)]
        _sum.update(dataset=name, host=HOST, single_seed_mean=float(np.mean(_single)),
                    single_seed_sd=float(np.std(_single, ddof=1)) if len(_single) > 1 else None)
        _save_pickle(f"arrays/ensemble_{name}.pkl", {k: v for k, v in _arr.items()})
        if not STORE.write_json(f"results/ensemble_{name}.json", _sum):
            raise RuntimeError("upload of the result failed")
        ev.log(f"{name}: single seeds {100 * _sum['single_seed_mean']:.2f} mean  |  ensemble "
               f"({_sum['combination']}) {100 * _sum['test'][_sum['combination']]:.2f}  |  with newcomer layer "
               f"{100 * _sum['final']['test']:.2f} (layer {'on' if _sum['newcomer_layer']['used'] else 'off'})")
        del _M, _D, _arr

    DONE = {}
    _units = [("seed", _n, _s) for _n in CFG["datasets"] for _s in CFG["seeds"]] + [("ens", _n, None) for _n in CFG["datasets"]]
    while True:
        _waiting = []
        for _kind, _name, _seed in _units:
            _unit = f"{_name}_seed{_seed}" if _kind == "seed" else f"ensemble_{_name}"
            if _unit in DONE:
                continue
            _res = f"results/closure_{_unit}.json" if _kind == "seed" else f"results/{_unit}.json"
            if STORE.read_json(_res):
                ev.log(f"{_unit}: already done, skipped"); DONE[_unit] = True; continue
            if _kind == "ens" and not all(f"{_name}_seed{_s}" in DONE for _s in CFG["seeds"]):
                _waiting.append(_unit); continue      # its seeds are still running (here or on another machine)
            if not CLAIMS.try_claim(_unit, 1):
                _c = CLAIMS.holder(_unit) or {}
                _age = (time.time() - _c.get("t_beat", time.time())) / 60
                ev.log(f"{_unit}: claimed by {_c.get('host', '?')} (last heartbeat {_age:.0f} min ago). If that machine "
                       f"or kernel has stopped, this one takes it over after {CLAIMS.stale / 60:.0f} min of silence.")
                _waiting.append(_unit); continue
            try:
                ev.log(f"{_unit}: start on {HOST}")
                if _kind == "seed":
                    _seed_unit(_name, _seed)
                else:
                    _ensemble_unit(_name)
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
        ev.log(f"waiting for {_waiting} (seeds still running here or on another machine); checking again in 5 min")
        time.sleep(300)
    return (DONE,)


@app.cell
def _(CFG, DONE, STORE, ev, mo):
    # ---- REPORT -----------------------------------------------------------------------------------------------------
    FREQDIFF = {"ICEWS14": (44.00, 0.29), "ICEWS18": (33.00, 0.11), "ICEWS05-15": (48.28, 0.11)}   # 4 seeds, freqdiff_seeds
    PAPER = {"ICEWS14": 50.9, "ICEWS18": 36.9, "ICEWS05-15": 54.7}
    _rows = ["| dataset | single seeds, mean ± sd | ensemble | + newcomer layer | gain over single | FreqDiff reproduced | FreqDiff paper |",
             "|---|---|---|---|---|---|---|"]
    _lrows = ["| dataset | level | n | single seed 0 | ensemble + layer |", "|---|---|---|---|---|"]
    for _n in CFG["datasets"]:
        _r = STORE.read_json(f"results/ensemble_{_n}.json")
        if not _r:
            _rows.append(f"| {_n} | not run yet | | | | | |"); continue
        _e, _f = 100 * _r["test"][_r["combination"]], 100 * _r["final"]["test"]
        _rows.append(f"| {_n} | {100 * _r['single_seed_mean']:.2f} ± {100 * (_r['single_seed_sd'] or 0):.2f} ({_r['n_seeds']} seeds) | {_e:.2f} ({_r['combination']}) "
                     f"| {_f:.2f} ({'on' if _r['newcomer_layer']['used'] else 'off'}) | {_f - 100 * _r['single_seed_mean']:+.2f} "
                     f"| {FREQDIFF[_n][0]:.2f} ± {FREQDIFF[_n][1]:.2f} | {PAPER[_n]:.1f} |")
        for _lv, _v in _r["by_witness_test"].items():
            if _v["n"]:
                _lrows.append(f"| {_n} | {_lv} | {_v['n']} | {100 * _v['seed0']:.2f} | {100 * _v['final']:.2f} |")
    REPORT = ("# Closure learner: seed ensemble and newcomer layer (test, time-aware filtered MRR x100)\\n\\n"
              + "\\n".join(_rows) + "\\n\\n## Per witness level (test)\\n\\n" + "\\n".join(_lrows) + "\\n")
    _p2 = STORE._lpath("reports/REPORT.md")
    ev.atomic_write_bytes(_p2, REPORT.encode())
    STORE.put("reports/REPORT.md")
    mo.md(REPORT)
    return


'''
nb = cut(nb, "@app.cell\ndef _(CFG, CLAIMS, DEVICE, FD, FD_REPO", 'if __name__ == "__main__":', RUN)
_a = '''    _fd_local = os.environ.get("EV_FD_REPO")    # offline test hook only (a local clone)
    FD_REPO = os.path.abspath(_fd_local) if _fd_local else ev.fetch_freqdiff(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    return FD_REPO, RAW, SHIMS'''
assert _a in nb
nb = nb.replace(_a, '''    return (RAW,)''')
nb = nb.replace("    CLAIMS = ev.Claims(STORE, HOST)", "    CLAIMS = ev.Claims(STORE, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = stopped")
nb = nb.replace("# Expert arbiter for event forecasting: our closure learner and FreqDiff (the 2026 state of the art) as two experts,\n# arbitrated per question.",
                "# Closure learner: 4-seed ensemble and newcomer layer on ICEWS14/18/05-15.")
assert "DUMP_CANDIDATES = True" in nb and 'prefix="closure_ensemble"' in nb and "stale_min=15" in nb
open(OUT, "w").write(nb)
print("written", OUT, len(nb.splitlines()), "lines")
