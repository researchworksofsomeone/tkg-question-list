"""Last list notebook (run log #183): Re-Temp one-copy seed 1, DiMNet one-copy seed 0, DiMNet seed 1, LogCL on ICEWS18 seed 0.
usage: build_last.py [OUT]"""
import os, re, sys, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); NB = "notebooks"
OUT = next((x for x in sys.argv[1:] if not x.startswith("--")), f"{NB}/listmodels3_molab.py"); tmp = tempfile.mktemp(suffix=".py")
subprocess.run([sys.executable, f"{HERE}/build_lists.py", tmp], check=True, stdout=subprocess.DEVNULL); nb = open(tmp).read(); os.remove(tmp)
def rep(a, b, n=1):
    global nb
    assert nb.count(a) == n, (nb.count(a), a[:90]); nb = nb.replace(a, b)
def between(a, b, new):
    global nb
    i = nb.index(a); j = nb.index(b, i); nb = nb[:i] + new + nb[j:]
between("    # Re-Temp and DiMNet with and without the day's question list (ICEWS14)", '    """)', '''    # LogCL on ICEWS18, and the missing seeds and corrected-data runs of Re-Temp and DiMNet

    - `released`: the authors' model code and inputs unchanged.
    - `strict`: the same, without the question list of the day being forecast (LogCL: a question sees only itself;
      Re-Temp and DiMNet: the list of the day before is used instead). Same definitions as in the earlier notebooks.

    **Eight runs:** Re-Temp on ICEWS14 with each event stored once, seed 1 (2); DiMNet on the same data, seed 0 (2);
    DiMNet on ICEWS14, seed 1 (2); LogCL on ICEWS18, seed 0 (2). LogCL's paper uses the README settings on ICEWS18.

    **Fixed before any result (run log #183):** see the README.

    **Time:** the first six runs together take about 1.5 hours (measured speeds of the earlier notebook). LogCL on ICEWS18
    is unknown until measured. The log prints the measured minutes of every epoch. Finished runs are skipped after a restart,
    and a stopped run resumes exactly. Results: `hf://buckets/<bucket>/listmodels3/`. Needs the GPU. No buttons, no timers.
''')
between("    CFG = dict(units=[", 'prefix="listmodels")', '''    CFG = dict(units=[("retemp_one_released", 1), ("retemp_one_strict", 1), ("dimnet_one_released", 0), ("dimnet_one_strict", 0),
                      ("dimnet_orig_released", 1), ("dimnet_orig_strict", 1), ("logcl_i18_released", 0), ("logcl_i18_strict", 0)], ''')
rep('prefix="listmodels")', 'prefix="listmodels3")'); rep('prefix="listmodels_smoke"', 'prefix="listmodels3_smoke"')
rep("    FD_REPO = ev.fetch_logcl(WORK, ev.log)\n", '    FD_REPO = ev.fetch_logcl(WORK, ev.log, ("ICEWS14", "ICEWS18"))\n')
rep("ev.write_list_shims(ev.write_tirgn_shims(WORK, ev.FD_SHIMS))", "ev.write_list_shims(ev.write_logcl_shims(ev.write_tirgn_shims(WORK, ev.FD_SHIMS)))")
rep("    return DATA, REPOS, SHIMS\n", "    return DATA, FD_REPO, REPOS, SHIMS\n")
rep("def _(DATA, DEVICE, REPOS, SHIMS, SMOKE, ev, os):", "def _(DATA, DEVICE, FD_REPO, REPOS, SHIMS, SMOKE, ev, os):")
rep('SHIMS, DATA["orig"], DEVICE, ev.log)\n', 'SHIMS, DATA["orig"], DEVICE, ev.log)\n    ev.logcl_preflight(FD_REPO, SHIMS, "ICEWS18", ev.log, DEVICE, False)\n')
rep("def _(CFG, CLAIMS, DATA, DEVICE, FD, HOST, PREFLIGHT_OK, REPOS, SHIMS, STORE, ev):", "def _(CFG, CLAIMS, DATA, DEVICE, FD, FD_REPO, HOST, PREFLIGHT_OK, REPOS, SHIMS, STORE, ev):")
rep("_commit = ev.LIST_REPOS[_kind][1]\n", '_commit = ev.LOGCL_COMMIT if _kind == "logcl" else ev.LIST_REPOS[_kind][1]\n')
rep("        _res, _dumps = ev.run_list_model(", '''        if _kind == "logcl":
            _res, _dumps = ev.run_logcl(FD_REPO, SHIMS, "ICEWS18", seed, _arm, ev.log, _ck, DEVICE, max_epochs=FD["max_epochs"])
            for _k in ("test", "test_strict_scoring"):
                if _k in _res:
                    _res[_k]["their_mrr"] = _res[_k]["filt_mrr"]
        else:
            _res, _dumps = ev.run_list_model(''')
between('    REPORT = "# Re-Temp and DiMNet, ICEWS14', "\n", '    REPORT = "# One-copy and seed 1 runs on ICEWS14, LogCL on ICEWS18 (paper: 35.67)\\n\\n" + "\\n".join(_rows) + _d + "\\n"')
rep("# Re-Temp and DiMNet with and without the day's question list, ICEWS14. Fully", "# LogCL on ICEWS18, and missing Re-Temp and DiMNet runs on ICEWS14, with and without the day's question list. Fully")
open(OUT, "w").write(nb); print("written", OUT, len(nb.splitlines()))
