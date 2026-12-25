"""Two notebooks (run log #202): third seeds, one row per event on ICEWS18, matched
controls for the day's question list, and Re-Temp outside ICEWS.
usage: build_controls.py retemp|logcl [OUT]"""
import os, re, sys, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); NB = "notebooks"
WHICH = sys.argv[1]; PRE = {"retemp": "listcontrols_retemp", "logcl": "listcontrols_logcl"}[WHICH]
OUT = next((x for x in sys.argv[2:] if not x.startswith("--")), f"{NB}/{PRE}_molab.py"); tmp = tempfile.mktemp(suffix=".py")
subprocess.run([sys.executable, f"{HERE}/build_last.py", tmp], check=True, stdout=subprocess.DEVNULL); nb = open(tmp).read(); os.remove(tmp)
LIB = open(f"{HERE}/lib_controls.py").read(); assert "'''" not in LIB and "\\N" not in LIB
def rep(a, b, n=1):
    global nb
    assert nb.count(a) == n, (nb.count(a), a[:90]); nb = nb.replace(a, b)
def between(a, b, new):
    global nb
    i = nb.index(a); j = nb.index(b, i); nb = nb[:i] + new + nb[j:]
rep("            fh.write(src)\n    return base_dir\n'''\n    import types as _types\n", "            fh.write(src)\n    return base_dir\n\n\n" + LIB + "'''\n    import types as _types\n")
ARMS = '''    - `released`: the authors' model code and inputs unchanged.
    - `strict`: the same, without the question list of the day being forecast. Same definitions as in the earlier notebooks.
    - `shuffled`: the true list, but every row gets the name of a random entity.
    - `nine`: only the rows of the nine relations that ICEWS stores twice get a wrong name. All other rows stay true.
    - `placebo`: as many rows as in `nine`, taken from the other relations, get a wrong name.
'''
if WHICH == "retemp":
    HEAD = '''    # Re-Temp: seeds, matched controls, one row per event on ICEWS18, and two datasets outside ICEWS

''' + ARMS + '''    - `active`: names are permuted among the entities on the list. `matched`: the list of an earlier day of similar size.
      `empty`: no list at all.

    **Runs** (one row per event on ICEWS18, seed 0, goes first): ICEWS14 controls, seeds 0 and 1 (12); ICEWS14 seed 2 (2); ICEWS18 seeds 1 and 2 (4); ICEWS18 controls, seed 0 (4);
    WIKI seed 0 (2); ICEWS18 with one row per event, seeds 0 and 1 (4); GDELT seed 0 (2); ICEWS05-15 seeds 1 and 2 (4).

    **Fixed before any result:** run log #202.
'''
    UNITS = [(f"retemp_one18_{a}", 0) for a in ("released", "strict")]
    UNITS += [(f"retemp_orig_{a}", s) for s in (0, 1) for a in ("nine", "placebo", "shuffled", "empty", "active", "matched")]
    UNITS += [(f"retemp_{d}_{a}", s) for d, s in (("orig", 2), ("i18", 1)) for a in ("released", "strict")]
    UNITS += [(f"retemp_i18_{a}", 0) for a in ("nine", "placebo", "shuffled", "empty")]
    UNITS += [(f"retemp_{d}_{a}", s) for d, s in (("wiki", 0), ("gdelt", 0), ("i18", 2), ("one18", 1), ("i0515", 1), ("i0515", 2)) for a in ("released", "strict")]
    TITLE = "Re-Temp: third seeds, matched list controls, one-row ICEWS18, GDELT and WIKI"
    PREFL = '''    ev.controls_preflight(REPOS["retemp"], SHIMS, DATA["orig"], DEVICE, ev.log)
    for _d in ("orig", "gdelt", "wiki"):
        ev.list_preflight("retemp", REPOS["retemp"], SHIMS, DATA[_d], DEVICE, ev.log)
'''
    KINDS = '("retemp",)'
else:
    HEAD = '''    # LogCL: seeds, matched controls and one row per event on ICEWS18

''' + ARMS + '''    - `aligned`: the true list in the same code path as `shuffled`, `nine` and `placebo`, so these differ only in the names on
      the list. `yesterday`: the previous day's list in that code path, which is how Re-Temp's `strict` is defined. In all five a question also sees its own subject and relation, as in `strict`.

    **Runs** (one row per event on ICEWS18, seed 0, goes first): ICEWS14 controls, seeds 0 and 1 (10); ICEWS14 seed 2 (2); ICEWS18 seed 1 (2); ICEWS18 with one row per event,
    seed 0 (2); ICEWS18 seed 2 (2).

    **Fixed before any result:** run log #202.
'''
    UNITS = [(f"logcl_one18_{a}", 0) for a in ("released", "strict")]
    UNITS += [(f"logcl_orig_{a}", s) for s in (0, 1) for a in ("aligned", "nine", "placebo", "shuffled", "yesterday")]
    UNITS += [(f"logcl_{d}_{a}", s) for d, s in (("orig", 2), ("i18", 1), ("i18", 2)) for a in ("released", "strict")]
    TITLE = "LogCL: third seeds, matched list controls and one-row ICEWS18"
    PREFL = '''    ev.logcl_controls_preflight(FD_REPO, SHIMS, "ICEWS14", ev.log, DEVICE)
    for _d in ("ICEWS18", ev.ONE_COPY_18):
        ev.logcl_preflight(FD_REPO, SHIMS, _d, ev.log, DEVICE, False)
'''
    KINDS = "()"
between("    # LogCL on ICEWS18, and the missing seeds", '    """)', HEAD + f'''
    **Time:** TIME_TEXT The log prints the measured minutes of every epoch.
    Finished runs are skipped after a restart, and a stopped run resumes exactly. Results: `hf://buckets/<bucket>/{PRE}/`.
    Needs the GPU. No buttons, no timers.
''')
rep("TIME_TEXT", {"retemp": "about 10 hours or less, from the speeds measured in the earlier runs; GDELT and WIKI are estimates.",
                  "logcl": "about 13 hours, from the speeds measured in the earlier runs."}[WHICH])
rows = ["                      " + ", ".join(f'("{a}", {s})' for a, s in UNITS[i:i + 4]) for i in range(0, len(UNITS), 4)]
between("    CFG = dict(units=[", 'prefix="listmodels3")', "    CFG = dict(units=[" + ",\n".join(rows).strip() + "], ")
rep('prefix="listmodels3")', f'prefix="{PRE}")'); rep('prefix="listmodels3_smoke"', f'prefix="{PRE}_smoke"')
rep('ev.fetch_logcl(WORK, ev.log, ("ICEWS14", "ICEWS18"))\n    ev.make_one_copy(FD_REPO, ev.log)\n    REPOS = ev.fetch_list_models(WORK, ev.log)\n',
    f'ev.fetch_logcl(WORK, ev.log, ("ICEWS14", "ICEWS18"))\n    ev.make_one_copy_18(FD_REPO, ev.log)\n    REPOS = ev.fetch_list_models(WORK, ev.log, {KINDS})\n')
between('    DATA = {"orig": ', "\n", '''    _d = lambda *p: os.path.join(FD_REPO, "data", *p)
    DATA = {"orig": _d("ICEWS14"), "i18": _d("ICEWS18"), "one18": _d(ev.ONE_COPY_18), "i0515": _d("ICEWS05-15")}'''
    + ('''
    DATA.update(gdelt=os.path.join(REPOS["retemp"], "data", "GDELT"), wiki=os.path.join(REPOS["retemp"], "data", "WIKI"))''' if WHICH == "retemp" else ""))
between('    for _kind in ("retemp", "dimnet"):\n', "    PREFLIGHT_OK = True", PREFL)
rep('ev.run_logcl(FD_REPO, SHIMS, "ICEWS18", seed', 'ev.run_logcl(FD_REPO, SHIMS, ev.os.path.basename(DATA[_data]), seed')
i = nb.index('    _d = ""\n    for _u in CFG["units"]:'); j = nb.index('    _p2 = STORE._lpath("reports/REPORT.md")', i)
nb = nb[:i] + r'''    _d = ""
    for _u in CFG["units"]:
        _x, _y = _R[_u], _R.get((_u[0].replace("released", "strict"), _u[1]))
        if _u[0].endswith("released") and _x and _y:
            _d += f"\n\n{_u[0]}, seed {_u[1]}: released minus strict {100 * (_x['test']['half_mrr'] - _y['test']['half_mrr']):+.2f} MRR."
        _z = _R.get((_u[0].rsplit("_", 1)[0] + "_aligned", _u[1]))
        if _x and _z and not _u[0].endswith("_aligned"):
            _d += f"\n\n{_u[0]}, seed {_u[1]}: aligned minus this run {100 * (_z['test']['half_mrr'] - _x['test']['half_mrr']):+.2f} MRR."
    REPORT = "# REPORT_TITLE\n\n" + "\n".join(_rows) + _d + "\n"
'''.replace("REPORT_TITLE", TITLE) + nb[j:]
rep("same weights, yesterday's list", "same weights, scored as `strict`")
between("# LogCL on ICEWS18, and missing Re-Temp and DiMNet runs", " Fully independent notebook.", f"# {TITLE}.")
assert "listmodels3" not in nb
open(OUT, "w").write(nb); print("written", OUT, len(nb.splitlines()), "units", len(UNITS))
