"""LogCL part 2 (run log #169): one-copy ICEWS14 (both arms, seed 0) and original ICEWS14 seed 1 (both arms), one notebook.
Lab #171: filter fixed on one-copy data, and a pair with --use-cl added.
usage: build_logcl_part2.py [OUT]"""
import os, re, sys, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); NB = "notebooks"
OUT = next((x for x in sys.argv[1:] if not x.startswith("--")), f"{NB}/logcl_part2b_molab.py"); tmp = tempfile.mktemp(suffix=".py")
subprocess.run([sys.executable, f"{HERE}/build_logcl_nb.py", "0", tmp], check=True, stdout=subprocess.DEVNULL); nb = open(tmp).read(); os.remove(tmp)
def rep(a, b, n=1):
    global nb
    assert nb.count(a) == n, (nb.count(a), a[:90]); nb = nb.replace(a, b)
i = nb.index("    # LogCL with and without the day's question list: ICEWS14, seed 0"); j = nb.index('    """)', i)
nb = nb[:i] + """    # LogCL part 2: events stored once, and a second seed (ICEWS14)

    ICEWS stores 8 event types as two rows with the actors reversed. The day's question list gives away the second row.

    **Six runs, same code:**

    1. `one_released`, seed 0: LogCL as released (README command), on ICEWS14 with one row per event.
    2. `one_strict`, seed 0: the same data, without the question list.
    3. `cl_released`, seed 0: original ICEWS14, README command plus `--use-cl` (the paper's contrastive loss).
    4. `cl_strict`, seed 0: the same, without the question list.
    5. `orig_released`, seed 1: README command, on the original ICEWS14.
    6. `orig_strict`, seed 1: the same, without the question list.

    Finished runs are skipped after a restart, and a stopped run resumes exactly from its last checkpoint.
    Results: `hf://buckets/<bucket>/logcl_part2b/`. Needs the GPU. No buttons, no timers.
""" + nb[j:]
rep('CFG = dict(dataset="ICEWS14", arms=["released", "strict"], seed=0, prefix="logcl_question_list_seed0")', 'CFG = dict(units=[("one_released", 0), ("one_strict", 0), ("cl_released", 0), ("cl_strict", 0), ("orig_released", 1), ("orig_strict", 1)], prefix="logcl_part2b")')
rep('prefix="logcl_question_list_seed0_smoke"', 'prefix="logcl_part2b_smoke"')
rep("    FD_REPO = ev.fetch_logcl(WORK, ev.log)\n", "    FD_REPO = ev.fetch_logcl(WORK, ev.log)\n    ev.make_one_copy(FD_REPO, ev.log)\n")
rep('    ev.logcl_preflight(FD_REPO, SHIMS, CFG["dataset"], ev.log, DEVICE)\n', '    for _ds, _cl in ((ev.ONE_COPY, False), ("ICEWS14", False), ("ICEWS14", True)):\n        ev.logcl_preflight(FD_REPO, SHIMS, _ds, ev.log, DEVICE, _cl)\n')
rep("def _(CFG, DEVICE, FD_REPO, SHIMS, SMOKE, ev):", "def _(DEVICE, FD_REPO, SHIMS, SMOKE, ev):")
rep('_t0, _ds = time.time(), CFG["dataset"]\n', '_t0 = time.time(); _data, _arm = arm.split("_"); _ds = dict(one=ev.ONE_COPY, orig="ICEWS14", cl="ICEWS14")[_data]\n')
rep("ev.run_logcl(FD_REPO, SHIMS, _ds, seed, arm, ev.log", "ev.run_logcl(FD_REPO, SHIMS, _ds, seed, _arm, ev.log")
rep('max_epochs=FD["max_epochs"])\n', 'max_epochs=FD["max_epochs"], use_cl=_data == "cl")\n')
rep('    _units = [(_a, CFG["seed"]) for _a in CFG["arms"]]\n', '    _units = CFG["units"]\n')
i = nb.index("    _R = {_a: STORE.read_json("); j = nb.index('    _p2 = STORE._lpath("reports/REPORT.md")', i)
nb = nb[:i] + '''    _R = {_u: STORE.read_json(f"results/logcl_{_u[0]}_seed{_u[1]}.json") for _u in CFG["units"]}
    _f = lambda d: f"{100 * d['filt_mrr']:.2f} | {100 * d['half_mrr']:.2f} | {100 * d['h1']:.1f} / {100 * d['h3']:.1f} / {100 * d['h10']:.1f}"
    _rows = ["| run | seed | MRR, their ranking | MRR, ties half | Hits@1/3/10 | best epoch |", "|---|---|---|---|---|---|"]
    _rows += [f"| {_u[0]} | {_u[1]} | {_f(_r['test'])} | {_r['best_epoch']} |" for _u, _r in _R.items() if _r]
    _d = ""
    for _n, _k in (("one", 0), ("cl", 0), ("orig", 1)):
        _x, _y = _R[(f"{_n}_released", _k)], _R[(f"{_n}_strict", _k)]
        if _x and _y:
            _d += f"\\\\n\\\\n{_n}: released minus strict {100 * (_x['test']['half_mrr'] - _y['test']['half_mrr']):+.2f} MRR (ties half)."
    REPORT = "# LogCL part 2, ICEWS14\\\\n\\\\n" + "\\\\n".join(_rows) + _d + "\\\\n"
'''.replace("\\\\n", "\\n") + nb[j:]
rep("# LogCL with and without the day's question list, ICEWS14, seed 0. Fully independent notebook.", "# LogCL part 2: one row per event, and a second seed, ICEWS14. Fully independent notebook.")
assert "question_list_seed0" not in nb and 'CFG["dataset"]' not in nb and "CFG['seed']" not in nb
open(OUT, "w").write(nb); print("written", OUT, len(nb.splitlines()))
