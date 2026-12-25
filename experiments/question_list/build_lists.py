"""Re-Temp and DiMNet with and without the day's question list (run log #173), ICEWS14, one notebook.
usage: build_lists.py [OUT]"""
import os, re, sys, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); NB = "notebooks"
OUT = next((x for x in sys.argv[1:] if not x.startswith("--")), f"{NB}/listmodels_molab.py"); tmp = tempfile.mktemp(suffix=".py")
subprocess.run([sys.executable, f"{HERE}/build_logcl_part2.py", tmp], check=True, stdout=subprocess.DEVNULL); nb = open(tmp).read(); os.remove(tmp)
LIB = open(f"{HERE}/lib_lists.py").read(); assert "'''" not in LIB and "\\N" not in LIB
def rep(a, b, n=1):
    global nb
    assert nb.count(a) == n, (nb.count(a), a[:90]); nb = nb.replace(a, b)
def between(a, b, new):
    global nb
    i = nb.index(a); j = nb.index(b, i); nb = nb[:i] + new + nb[j:]
rep("    return out, dumps\n'''\n    import types as _types\n", "    return out, dumps\n" + LIB + "'''\n    import types as _types\n")
between("    # LogCL part 2: events stored once", '    """)', '''    # Re-Temp and DiMNet with and without the day's question list (ICEWS14)

    LogCL lost 7.45 MRR when the day's question list was taken away. This notebook asks the same of two more published models,
    with their own code: **Re-Temp** (EMNLP Findings 2023) and **DiMNet** (ACL Findings 2025).

    - `released`: their model code and inputs unchanged.
    - `strict`: same model, loss, schedule and stopping rule. The question list of the day being forecast is replaced by the
      list of the day before. No module is removed.
    - `onedir` (DiMNet only): forward and inverse questions are answered separately. DiMNet answers both together, so its
      list can also give away the answer through the inverse question.

    **Nine runs:** Re-Temp seed 0 (2), DiMNet seed 0 (3), Re-Temp seed 1 (2), Re-Temp seed 0 with one row per event (2).

    **Fixed before any result (run log #173):** a model counts as confirmed if released minus strict is at least 4 test MRR.

    **Time:** unknown until measured. The log prints the measured minutes of every epoch. Finished runs are skipped after a
    restart, and a stopped run resumes exactly. Results: `hf://buckets/<bucket>/listmodels/`. Needs the GPU. No buttons, no timers.
''')
between("    CFG = dict(units=[", "\n", '''    CFG = dict(units=[("retemp_orig_released", 0), ("retemp_orig_strict", 0), ("dimnet_orig_released", 0), ("dimnet_orig_onedir", 0),
                      ("dimnet_orig_strict", 0), ("retemp_orig_released", 1), ("retemp_orig_strict", 1), ("retemp_one_released", 0),
                      ("retemp_one_strict", 0)], prefix="listmodels")''')
rep('prefix="logcl_part2b_smoke"', 'prefix="listmodels_smoke"')
rep("    # ---- CODE: the authors' LogCL repository at the pinned commit (data included) and the DGL stand-in ---------------\n",
    "    # ---- CODE: both repositories at pinned commits; the data (same files as theirs) comes from LogCL's repository ------\n")
rep("    SHIMS = ev.write_logcl_shims(ev.write_tirgn_shims(WORK, ev.FD_SHIMS))\n    return FD_REPO, SHIMS\n",
    "    REPOS = ev.fetch_list_models(WORK, ev.log)\n    SHIMS = ev.write_list_shims(ev.write_tirgn_shims(WORK, ev.FD_SHIMS))\n"
    '    DATA = {"orig": os.path.join(FD_REPO, "data", "ICEWS14"), "one": os.path.join(FD_REPO, "data", ev.ONE_COPY)}\n    return DATA, REPOS, SHIMS\n')
rep("def _(DEVICE, FD_REPO, SHIMS, SMOKE, ev):\n    # ---- PREFLIGHT: global graph equals theirs; strict scoring is exact; one training step per arm; before training ------\n",
    "def _(DATA, DEVICE, REPOS, SHIMS, SMOKE, ev):\n    # ---- PREFLIGHT: one training step per arm; the list changes released scores and never strict ones; before training ---\n")
rep("LogCL needs the GPU", "These models need the GPU")
rep("        _torch.Tensor.cuda = lambda self, *a, **k: self   # offline CPU test hook only\n",
    '        _torch.Tensor.cuda = lambda self, *a, **k: self   # offline CPU test hook only\n        ev.DiMNetRun.H = int(os.environ.get("LCL_H", "10"))\n')
rep("def _(DATA, DEVICE, REPOS, SHIMS, SMOKE, ev):", "def _(DATA, DEVICE, REPOS, SHIMS, SMOKE, ev, os):")
between("    for _ds, _cl in ((ev.ONE_COPY", "    PREFLIGHT_OK = True", '''    for _kind in ("retemp", "dimnet"):
        ev.list_preflight(_kind, REPOS[_kind], SHIMS, DATA["orig"], DEVICE, ev.log)
''')
rep("def _(CFG, CLAIMS, DEVICE, FD, FD_REPO, HOST, PREFLIGHT_OK, SHIMS, STORE, ev):", "def _(CFG, CLAIMS, DATA, DEVICE, FD, HOST, PREFLIGHT_OK, REPOS, SHIMS, STORE, ev):")
between('        _t0 = time.time(); _data, _arm = arm.split("_")', "        _rel, _buf =", '''        _t0 = time.time(); _kind, _data, _arm = arm.split("_"); _commit = ev.LIST_REPOS[_kind][1]
        _ck = ev.PhaseCkpt(STORE, f"{arm}_seed{seed}", dict(commit=_commit, seed=seed, arm=arm, epochs=FD["max_epochs"]), every_min=FD["every_min"], log=ev.log)
        _res, _dumps = ev.run_list_model(_kind, REPOS[_kind], SHIMS, DATA[_data], _data, seed, _arm, ev.log, _ck, DEVICE, max_epochs=FD["max_epochs"])
''')
rep("commit=ev.LOGCL_COMMIT, session_h", "commit=_commit, session_h")
rep('f"arrays/logcl_{arm}_seed{seed}.npz"', 'f"arrays/{arm}_seed{seed}.npz"'); rep('f"results/logcl_{arm}_seed{seed}.json"', 'f"results/{arm}_seed{seed}.json"'); rep('f"logcl_{_name}_seed{_seed}"', 'f"{_name}_seed{_seed}"')
i = nb.index("    _R = {_u: STORE.read_json("); j = nb.index('    _p2 = STORE._lpath("reports/REPORT.md")', i)
nb = nb[:i] + r'''    _R = {_u: STORE.read_json(f"results/{_u[0]}_seed{_u[1]}.json") for _u in CFG["units"]}
    _rows = ["| run | seed | MRR, their ranking | MRR, ties half | Hits@1/3/10 | valid MRR | best epoch | same weights, yesterday's list |", "|---|---|---|---|---|---|---|---|"]
    for _u, _r in _R.items():
        if _r:
            _t, _s = _r["test"], _r.get("test_strict_scoring")
            _rows.append(f"| {_u[0]} | {_u[1]} | {100 * _t['their_mrr']:.2f} | {100 * _t['half_mrr']:.2f} | {100 * _t['h1']:.1f} / {100 * _t['h3']:.1f} / {100 * _t['h10']:.1f} | "
                         f"{100 * _r['valid']:.2f} | {_r['best_epoch']} | " + (f"{100 * _s['half_mrr']:.2f} |" if _s else "|"))
    _d = ""
    for _u in CFG["units"]:
        _x, _y = _R[_u], _R.get((_u[0].replace("released", "strict"), _u[1]))
        if _u[0].endswith("released") and _x and _y:
            _d += f"\n\n{_u[0]}, seed {_u[1]}: released minus strict {100 * (_x['test']['half_mrr'] - _y['test']['half_mrr']):+.2f} MRR."
    REPORT = "# Re-Temp and DiMNet, ICEWS14 (their papers: 48.04 and 45.72; DiMNet's paper uses another split)\n\n" + "\n".join(_rows) + _d + "\n"
''' + nb[j:]
rep("# LogCL part 2: one row per event, and a second seed, ICEWS14. Fully independent notebook.", "# Re-Temp and DiMNet with and without the day's question list, ICEWS14. Fully independent notebook.")
assert "logcl_part2" not in nb.split("# ---- CONFIG")[1]
open(OUT, "w").write(nb); print("written", OUT, len(nb.splitlines()))
