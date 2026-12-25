"""Builds the DyHist notebook from the tested LogCL controls notebook (bucket, claims, exact resume, report)."""
import re,sys
N='notebooks/'; L='experiments/dyhist/'
nb=open(N+'listcontrols_logcl_molab.py').read()
def rep(a,b):
    global nb
    assert nb.count(a)==1,(nb.count(a),a[:70]); nb=nb.replace(a,b)
def between(a,b,new):
    global nb
    assert nb.count(a)==1,(nb.count(a),a[:70]); i=nb.index(a); j=nb.index(b,i); nb=nb[:i]+new+nb[j:]
T='DyHist on ICEWS14, with and without the question list of the day'
between('# LogCL: third seeds, matched list controls and one-row ICEWS18.',' Fully independent notebook.',f'# {T}.')
between('    # LogCL: seeds, matched controls and one row per event on ICEWS18\n','    """)',f'''    # {T}

    DyHist (Findings of EMNLP 2026), the authors' code at a pinned commit with their released ICEWS14 settings.

    - `released`: the authors' model code. For each day the model receives every question of that day.
    - `strict`: the same layers, loss and schedule, but each question sees only itself.

    **Runs:** ICEWS14, seed 0, both versions (2).

    **Fixed before any result** (run log #222): the list should be worth at least 3 MRR, with at least 70% of it in the nine
    relations that ICEWS stores twice. A miss is reported as a miss.

    **Time:** an estimate of 3 to 6 hours, scaled from LogCL; DyHist itself has not been timed on this GPU. The log prints the measured minutes of every epoch.
    Finished runs are skipped after a restart, and a stopped run resumes exactly. Results: `hf://buckets/<bucket>/listcontrols_dyhist/`.
    Needs the GPU. No buttons, no timers.
''')
rep("'''\n    import types as _types","\n\n"+open(L+'lib_dyhist.py').read()+"'''\n    import types as _types")
between('    CFG = dict(units=[','\n    FD = dict(','    CFG = dict(units=[("dyhist_orig_released", 0), ("dyhist_orig_strict", 0)], prefix="listcontrols_dyhist")')
rep('prefix="listcontrols_logcl_smoke"','prefix="listcontrols_dyhist_smoke"')
between('    FD_REPO = ev.fetch_logcl(WORK','    return DATA, FD_REPO','''    FD_REPO = ev.fetch_logcl(WORK, ev.log, ("ICEWS14",))
    REPOS = {"dyhist": ev.fetch_dyhist(WORK, FD_REPO, ev.log)}
    SHIMS = ev.write_list_shims(ev.write_logcl_shims(ev.write_tirgn_shims(WORK, ev.FD_SHIMS)))
    DATA = {"orig": "ICEWS14"}
''')
rep('# ---- CODE: both repositories at pinned commits; the data (same files as theirs) comes from LogCL\'s repository ------',"# ---- CODE: DyHist at a pinned commit; its repository ships no data, so ICEWS14 comes from LogCL's repository ------")
between('        ev.DiMNetRun.H = ','    PREFLIGHT_OK = True','    ev.dyhist_preflight(REPOS["dyhist"], SHIMS, "ICEWS14", ev.log, DEVICE)\n')
between('_commit = ev.LOGCL_COMMIT if','\n','_commit = ev.DYHIST_COMMIT')
between('        if _kind == "logcl":\n','        _rel, _buf = ','''        _res, _dumps = ev.run_dyhist(REPOS["dyhist"], SHIMS, DATA[_data], seed, _arm, ev.log, _ck, DEVICE, max_epochs=FD["max_epochs"])
        _res["test"]["their_mrr"] = _res["test"]["object_mrr"]
''')
rep('| MRR, their ranking | MRR, ties half |','| MRR, object direction only | MRR, both directions |'); rep('| valid MRR | best epoch |','| valid MRR, object | best epoch |')
rep('# LogCL: third seeds, matched list controls and one-row ICEWS18\\n','# '+T+'\\n')
o=N+'dyhist_list_molab.py'; open(o,'w').write(nb); print('written',o,len(nb.splitlines()))
