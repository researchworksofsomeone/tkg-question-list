"""Re-Temp and DiMNet with and without the day's question list on ICEWS18 and ICEWS05-15 (run log #179).
usage: build_lists2.py [OUT]"""
import os, re, sys, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); NB = "notebooks"
OUT = next((x for x in sys.argv[1:] if not x.startswith("--")), f"{NB}/listmodels2_molab.py"); tmp = tempfile.mktemp(suffix=".py")
subprocess.run([sys.executable, f"{HERE}/build_lists.py", tmp], check=True, stdout=subprocess.DEVNULL); nb = open(tmp).read(); os.remove(tmp)
def rep(a, b, n=1):
    global nb
    assert nb.count(a) == n, (nb.count(a), a[:90]); nb = nb.replace(a, b)
def between(a, b, new):
    global nb
    i = nb.index(a); j = nb.index(b, i); nb = nb[:i] + new + nb[j:]
between("    # Re-Temp and DiMNet with and without the day's question list (ICEWS14)", '    """)', '''    # Re-Temp and DiMNet with and without the day's question list (ICEWS18 and ICEWS05-15)

    On ICEWS14, Re-Temp lost 7.33 MRR when the day's question list was taken away, and LogCL lost 7.45. This notebook asks
    whether the same happens on larger datasets, with the authors' own code.

    - `released`: their model code and inputs unchanged.
    - `strict`: the same, but the question list of the day being forecast is replaced by the list of the day before.

    **Six runs, seed 0:** Re-Temp on ICEWS18 (2), Re-Temp on ICEWS05-15 (2), DiMNet on ICEWS18 (2).

    **Fixed before any result (run log #179):** the loss counts as confirmed on a dataset if it is at least 4 test MRR
    (2 on ICEWS18, where the small network's whole gain was 4.3 to 4.7).

    **Time:** unknown until measured. The log prints the measured minutes of every epoch. Finished runs are skipped after a
    restart, and a stopped run resumes exactly. Results: `hf://buckets/<bucket>/listmodels2/`. Needs the GPU. No buttons, no timers.
''')
between("    CFG = dict(units=[", 'prefix="listmodels")', '''    CFG = dict(units=[("retemp_i18_released", 0), ("retemp_i18_strict", 0), ("retemp_i0515_released", 0), ("retemp_i0515_strict", 0),
                      ("dimnet_i18_released", 0), ("dimnet_i18_strict", 0)], ''')
rep('prefix="listmodels")', 'prefix="listmodels2")'); rep('prefix="listmodels_smoke"', 'prefix="listmodels2_smoke"')
between('    DATA = {"orig": ', "\n", '    DATA = {"orig": os.path.join(FD_REPO, "data", "ICEWS14"), "i18": os.path.join(FD_REPO, "data", "ICEWS18"), "i0515": os.path.join(FD_REPO, "data", "ICEWS05-15")}')
between('    REPORT = "# Re-Temp and DiMNet, ICEWS14', "\n", '    REPORT = "# Re-Temp and DiMNet, ICEWS18 and ICEWS05-15 (Re-Temp paper: 35.82 and 56.30)\\n\\n" + "\\n".join(_rows) + _d + "\\n"')
rep("# Re-Temp and DiMNet with and without the day's question list, ICEWS14. Fully", "# Re-Temp and DiMNet with and without the day's question list, ICEWS18 and ICEWS05-15. Fully")
open(OUT, "w").write(nb); print("written", OUT, len(nb.splitlines()))
