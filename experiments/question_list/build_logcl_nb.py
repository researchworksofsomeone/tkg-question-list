"""LogCL with and without the day's question list (run log #153-#157), one seed, ICEWS14. Built from the proven TiRGN
notebook's infrastructure plus lib_logcl.py. usage: build_logcl_nb.py SEED [OUT]"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); NB = "notebooks"
SEED = int(sys.argv[1])
OUT = next((x for x in sys.argv[2:] if not x.startswith("--")), f"{NB}/logcl_question_list_seed{SEED}_molab.py")
PRE = f"logcl_question_list_seed{SEED}"
nb = open("not_in_paper/notebooks/tirgn_i18_seed0_molab.py").read(); LIB = open(f"{HERE}/lib_logcl.py").read(); assert "'''" not in LIB


def rep(a, b):
    global nb
    assert nb.count(a) == 1, (nb.count(a), a[:80]); nb = nb.replace(a, b)


def between(a, b, new):
    global nb
    i = nb.index(a); j = nb.index(b, i); nb = nb[:i] + new + nb[j:]


rep("    return summ, dump\n'''\n    import types as _types\n", "    return summ, dump\n" + LIB + "'''\n    import types as _types\n")
between("@app.cell(hide_code=True)\ndef _(mo):", "@app.cell\ndef _():\n    # ---- SETUP ---", f'''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # LogCL with and without the day's question list: ICEWS14, seed {SEED}

    **Question.** LogCL scores a day's questions together. Each candidate entity is gated by the relations it is itself
    asked about that day. Those questions are made from that day's true facts. How much of LogCL's score depends on this?

    **Two runs, same code, same README command, same seed:**

    - `released`: the authors' model code unchanged (github.com/WeiChen3690/LogCL, commit 0c0f553).
    - `strict`: each question sees only itself. The gate uses the question's own subject and relation, and every
      candidate gets the zero gate their code gives to entities that are not asked about. The global graph holds all
      past facts, not those picked by the day's questions. It is trained this way from the start.

    The released weights are also tested once with strict scoring. That number mixes the lost information with a change
    the model was not trained for, so the retrained `strict` run is the one that decides.

    **Decision rule, fixed before any result (run log #157):** released minus strict, test MRR. Below 1.0: dead as an
    explanation. 1.0 to 1.5: dropped as a headline. Above 1.5 on both seeds: goes on to more datasets and models.

    **Their rules kept:** days in order, validation from the second epoch, best filtered validation MRR, stop after 5 epochs
    without a new best. The README command does not switch on their contrastive loss, so neither do we.

    **Time:** unknown until measured. The log prints the measured minutes of every epoch. Needs the GPU.
    Checkpoints go to the bucket every 10 minutes and after every epoch, and a restart resumes exactly.
    Results: `hf://buckets/<bucket>/{PRE}/`.
    """)
    return


''')
between("    CFG = dict(datasets=['ICEWS18']", "    return CFG, FD\n", f'''    CFG = dict(dataset="ICEWS14", arms=["released", "strict"], seed={SEED}, prefix="{PRE}")
    FD = dict(max_epochs=None, every_min=10)   # None = their default
    if SMOKE:
        CFG.update(prefix="{PRE}_smoke")
        FD.update(max_epochs=int(os.environ.get("EV_SMOKE_EPOCHS", "2")), every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
''')
between("    # ---- CODE: the authors' TiRGN", "    return FD_REPO, SHIMS\n", '''    # ---- CODE: the authors' LogCL repository at the pinned commit (data included) and the DGL stand-in ---------------
    FD_REPO = ev.fetch_logcl(WORK, ev.log)
    SHIMS = ev.write_logcl_shims(ev.write_tirgn_shims(WORK, ev.FD_SHIMS))
''')
between("    # ---- PREFLIGHT:", "    import torch as _torch", "    # ---- PREFLIGHT: global graph equals theirs; strict scoring is exact; one training step per arm; before training ------\n")
rep("TiRGN needs the GPU (the authors' layers call .cuda())", "LogCL needs the GPU")
between('    for _name in CFG["datasets"]:\n        ev.tirgn_preflight', "    PREFLIGHT_OK = True", '    ev.logcl_preflight(FD_REPO, SHIMS, CFG["dataset"], ev.log, DEVICE)\n')
between("    def _cogn(name, seed):", "    DONE = {}\n", '''    def _run(arm, seed):
        import io as _io
        _t0, _ds = time.time(), CFG["dataset"]
        _ck = ev.PhaseCkpt(STORE, f"logcl_{arm}_{_ds}_seed{seed}", dict(commit=ev.LOGCL_COMMIT, seed=seed, arm=arm, epochs=FD["max_epochs"]),
                           every_min=FD["every_min"], log=ev.log)
        _res, _dumps = ev.run_logcl(FD_REPO, SHIMS, _ds, seed, arm, ev.log, _ck, DEVICE, max_epochs=FD["max_epochs"])
        _rel, _buf = f"arrays/logcl_{arm}_seed{seed}.npz", _io.BytesIO()
        ev.np.savez_compressed(_buf, **{f"{_k}_{_a}": _v for _k, _d in _dumps.items() for _a, _v in _d.items()})
        ev.atomic_write_bytes(STORE._lpath(_rel), _buf.getvalue())
        if not STORE.put(_rel):
            raise RuntimeError(f"upload of {_rel} failed")
        if not STORE.write_json(f"results/logcl_{arm}_seed{seed}.json", dict(_res, host=HOST, commit=ev.LOGCL_COMMIT, session_h=(time.time() - _t0) / 3600)):
            raise RuntimeError("upload of the result failed")

    _units = [(_a, CFG["seed"]) for _a in CFG["arms"]]
''')
rep('_unit = f"tirgn_{_name}_seed{_seed}"', '_unit = f"logcl_{_name}_seed{_seed}"')
rep("                _cogn(_name, _seed)\n", "                _run(_name, _seed)\n")
between("    # ---- REPORT ---", '    _p2 = STORE._lpath("reports/REPORT.md")', '''    # ---- REPORT: test, time-aware filtered MRR x100 ------------------------------------------------------------------
    _R = {_a: STORE.read_json(f"results/logcl_{_a}_seed{CFG['seed']}.json") for _a in CFG["arms"]}
    _f = lambda d: f"{100 * d['filt_mrr']:.2f} | {100 * d['half_mrr']:.2f} | {100 * d['h1']:.1f} / {100 * d['h3']:.1f} / {100 * d['h10']:.1f}"
    _rows = ["| run | MRR, their ranking | MRR, ties half | Hits@1/3/10 | best epoch |", "|---|---|---|---|---|"]
    _rows += [f"| {_a} | {_f(_r['test'])} | {_r['best_epoch']} |" for _a, _r in _R.items() if _r]
    if _R["released"]:
        _rows.append(f"| released weights, strict scoring at test only | {_f(_R['released']['test_strict_scoring'])} | |")
    _d = f"\\n\\nReleased minus strict: {100 * (_R['released']['test']['half_mrr'] - _R['strict']['test']['half_mrr']):+.2f} MRR (ties half)." if all(_R.values()) else ""
    REPORT = f"# LogCL and the day's question list, {CFG['dataset']}, seed {CFG['seed']} (LogCL paper: {ev.LOGCL_PAPER[CFG['dataset']]})\\n\\n" + "\\n".join(_rows) + _d + "\\n"
''')
rep("# TiRGN reproduction, seed 0: ICEWS18. Fully independent notebook.", f"# LogCL with and without the day's question list, ICEWS14, seed {SEED}. Fully independent notebook.")
assert "tirgn_i18" not in nb
open(OUT, "w").write(nb); print("written", OUT, len(nb.splitlines()))
