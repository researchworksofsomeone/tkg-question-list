"""Assembles one NADEx reproduction notebook (one seed, ICEWS14/18/05-15) from the wide-notebook infrastructure
(bucket, claims, exact-resume checkpoints) and lib_nadex.py. Usage: python3 build_nadex_nb.py OUT SEED"""
import os, sys, json, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
OUT, SEED = sys.argv[1], int(sys.argv[2])
DATASETS = ["ICEWS14", "ICEWS18", "ICEWS05-15"]
PREFIX = f"nadex_seed{SEED}"
TITLE = f"NADEx reproduction, seed {SEED}: ICEWS14, ICEWS18, ICEWS05-15"

_tmp = tempfile.mktemp(suffix=".py", dir=HERE)
spec = dict(prefix=PREFIX, datasets=[], seeds=[], fd_datasets=DATASETS, fd_seeds=[SEED], title=TITLE, part="")
subprocess.run([sys.executable, os.path.join(HERE, "build_wide_nb.py"), _tmp, json.dumps(spec)], check=True,
               stdout=subprocess.DEVNULL)
nb = open(_tmp).read(); os.remove(_tmp)


def cut(text, start, end, new):
    i = text.index(start); j = text.index(end, i)
    assert text.count(start) == 1, start[:60]
    return text[:i] + new + text[j:]


# 1. library: the NADEx driver goes after the FreqDiff driver it builds on
lib = open(os.path.join(HERE, "lib_nadex.py")).read()
assert "'''" not in lib
_a = "'''\n    import types as _types\n    ev = _types.ModuleType(\"ev\")"
assert nb.count(_a) == 1
nb = nb.replace(_a, "\n" + lib + _a)

# 2. title and description
MD = '''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ''' + TITLE + '''

    **What runs:** NADEx (Negative-Aware Diffusion, EACL 2026), from the authors' own code at a pinned commit, on ICEWS14,
    ICEWS18 and ICEWS05-15 with seed ''' + str(SEED) + '''. The protocol is the one in the authors' README: train with the
    default settings (best epoch chosen on validation MRR, early stopping with patience 20), then test the best
    checkpoint with the flags the README gives for each dataset. Both test numbers are reported.

    The release does not run as published (two modules it imports are missing under those names, and three paths
    point at the authors' own disks). The notebook fixes exactly those lines and logs each fix; nothing in the model,
    the training or the evaluation is changed.

    This notebook is fully independent (its own bucket folder), so it can run on its own machine at the same time as
    the other seeds. Each run saves checkpoints to the bucket while it trains, so a crash resumes exactly; finished
    runs are skipped. No retries: if anything fails, the notebook stops at once with the full error.

    **Results.** `hf://buckets/<bucket>/''' + PREFIX + '''/`: `results/*.json`, `reports/REPORT.md`, `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP'''
nb = cut(nb, "@app.cell(hide_code=True)\ndef _(mo):\n    mo.md(r\"\"\"\n    # ", "@app.cell\ndef _():\n    # ---- SETUP", "")
nb = nb.replace("@app.cell\ndef _():\n    # ---- SETUP", MD, 1)

# 3. config: only what NADEx needs
CONF = '''    CFG = dict(datasets=%s, seed=%d, prefix="%s")
    FD = dict(n_epochs=100, top_k=10, every_min=10)   # NADEx: the authors' default epochs (patience 20 is their default too)
    if SMOKE:
        CFG.update(datasets=["ICEWS14"], prefix="%s_smoke")
        FD.update(n_epochs=1, every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
''' % (DATASETS, SEED, PREFIX, PREFIX)
nb = cut(nb, "    CFG = dict(\n", "    return CFG, FD", CONF)

# 4. code: the authors' NADEx repository (no RE-GCN download: NADEx ships its own copy of the splits)
_a = """    RAW = ev.fetch_data(os.path.join(WORK, "data"), ev.download, ev.log)
    _fd_local = os.environ.get("EV_FD_REPO")    # offline test hook only (a local clone)
    FD_REPO = os.path.abspath(_fd_local) if _fd_local else ev.fetch_freqdiff(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    return FD_REPO, RAW, SHIMS"""
assert nb.count(_a) == 1
nb = nb.replace(_a, """    FD_REPO = ev.fetch_nadex(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    return FD_REPO, SHIMS""")
nb = nb.replace("# ---- DATA AND CODE: RE-GCN splits (our learner) and the authors' FreqDiff repository",
                "# ---- CODE: the authors' NADEx repository (data included), with the logged port fixes")

RUN = '''@app.cell
def _(CFG, FD_REPO, SHIMS, ev):
    # ---- PREFLIGHT: every file NADEx reads, its imports and the patched training loop, checked before training ------
    for _name in CFG["datasets"]:
        ev.nadex_preflight(FD_REPO, SHIMS, _name, ev.log)
    PREFLIGHT_OK = True
    return (PREFLIGHT_OK,)


@app.cell
def _(CFG, CLAIMS, FD, FD_REPO, HOST, PREFLIGHT_OK, SHIMS, STORE, ev, np):
    # ---- RUN: one unit per dataset (train, then the README test); finished units are skipped; no retries -------------
    import traceback, gc, time

    def _metrics(out):
        return {k: dict(MRR=float(np.mean(1.0 / v["frank"])), hits1=float(np.mean(v["frank"] <= 1)),
                        hits3=float(np.mean(v["frank"] <= 3)), hits10=float(np.mean(v["frank"] <= 10)),
                        n=int(len(v["frank"]))) for k, v in out.items()}

    def _nadex(name, seed):
        _t0 = time.time()
        _ck = ev.PhaseCkpt(STORE, f"nadex_{name}_seed{seed}", dict(nadex=ev.NADEX_COMMIT, seed=seed, **FD),
                           every_min=FD["every_min"], log=ev.log)
        # phase 1: the authors' training run (default flags); its own final test of the best checkpoint
        _p1 = STORE.read_json(f"results/nadex_{name}_seed{seed}.train.json")
        if not _p1:
            _out = ev.run_nadex(FD_REPO, SHIMS, name, FD["n_epochs"], seed, ev.log, ck=_ck, topk=FD["top_k"],
                                device_gpu=0, every_min=FD["every_min"])
            _st = _ck.load("fd_state")
            _p1 = dict(default_flags=_metrics(_out), best_epoch=int(_st["best"][2]), last_epoch=int(_st["epoch"]),
                       train_wall_h=(time.time() - _t0) / 3600)
            if not STORE.write_json(f"results/nadex_{name}_seed{seed}.train.json", _p1):
                raise RuntimeError("upload of the training result failed")
        # phase 2: the authors' --test run with the README flags for this dataset
        _t1 = time.time()
        _out = ev.run_nadex(FD_REPO, SHIMS, name, FD["n_epochs"], seed, ev.log, ck=_ck, test_only=True,
                            topk=FD["top_k"], device_gpu=0, every_min=FD["every_min"])
        _res = dict(_metrics(_out), default_flags=_p1["default_flags"], readme_flags=ev.NADEX_TEST_FLAGS[ev.NADEX_NAME[name]],
                    best_epoch=_p1["best_epoch"], last_epoch=_p1["last_epoch"], dataset=name, seed=seed, host=HOST,
                    commit=ev.NADEX_COMMIT, port_fixes=[w for *_x, w in ev.NADEX_PORT_FIXES],
                    wall_h=_p1["train_wall_h"] + (time.time() - _t1) / 3600)
        if not STORE.write_json(f"results/nadex_{name}_seed{seed}.json", _res):
            raise RuntimeError("upload of the result failed")
        ev.log(f"nadex_{name}_seed{seed}: test MRR {_res['test']['MRR']:.4f} with the README flags, "
               f"{_res['default_flags']['test']['MRR']:.4f} with default flags ({_res['wall_h']:.1f} h)")

    _units = [(_n, CFG["seed"]) for _n in CFG["datasets"]]
    DONE = {}
    while True:
        _waiting = []
        for _name, _seed in _units:
            _unit = f"nadex_{_name}_seed{_seed}"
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
                _nadex(_name, _seed)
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
def _(CFG, DONE, STORE, ev, mo):
    # ---- REPORT -----------------------------------------------------------------------------------------------------
    # Test time-aware filtered MRR x100. NADEx paper (EACL 2026); ours = closure learner, 4 seeds; FreqDiff reproduced
    # from its authors' code, 4 seeds. All on the same facts (NADEx's copies of the splits match ours fact for fact).
    PAPER = {"ICEWS14": 49.03, "ICEWS18": 36.84, "ICEWS05-15": 52.17}
    OURS = {"ICEWS14": "47.61 ± 0.14", "ICEWS18": "35.23 ± 0.03", "ICEWS05-15": "53.27 ± 0.09"}
    FDR = {"ICEWS14": "44.00 ± 0.29", "ICEWS18": "33.00 ± 0.11", "ICEWS05-15": "48.28 ± 0.11"}
    _rows = ["| dataset | NADEx, README test flags | NADEx, default flags | best epoch | NADEx paper | ours (4 seeds) | FreqDiff reproduced (4 seeds) |",
             "|---|---|---|---|---|---|---|"]
    for _n in CFG["datasets"]:
        _r = STORE.read_json(f"results/nadex_{_n}_seed{CFG['seed']}.json")
        if _r:
            _rows.append(f"| {_n} | {100 * _r['test']['MRR']:.2f} | {100 * _r['default_flags']['test']['MRR']:.2f} | "
                         f"{_r['best_epoch']} | {PAPER.get(_n, '-')} | {OURS.get(_n, '-')} | {FDR.get(_n, '-')} |")
        else:
            _rows.append(f"| {_n} | not run yet | | | {PAPER.get(_n, '-')} | {OURS.get(_n, '-')} | {FDR.get(_n, '-')} |")
    REPORT = (f"# NADEx reproduction, seed {CFG['seed']} (test, time-aware filtered MRR x100)\\n\\n" + "\\n".join(_rows) + "\\n")
    _p2 = STORE._lpath("reports/REPORT.md")
    ev.atomic_write_bytes(_p2, REPORT.encode())
    STORE.put("reports/REPORT.md")
    mo.md(REPORT)
    return


'''
nb = cut(nb, "@app.cell\ndef _(CFG, FD_REPO, SHIMS, ev):\n    # ---- PREFLIGHT", 'if __name__ == "__main__":', RUN)
nb = nb.replace("# " + TITLE + ". Fully independent notebook.", "# " + TITLE + ". Fully independent notebook.")
for bad in ("fetch_freqdiff(WORK", "freqdiff_preflight(", "RAW"):
    assert bad not in nb.split("LIB_SRC = r'''")[0] + nb.split("ev = _types.ModuleType")[1], bad
open(OUT, "w").write(nb)
print("written", OUT, len(nb.splitlines()), "lines")
