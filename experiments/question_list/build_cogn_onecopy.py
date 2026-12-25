"""CognTKE on one-copy ICEWS14, seeds 0 and 1 (run log #177): the published list-free model for the changed ranking.
usage: build_cogn_onecopy.py [OUT]"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); NB = "notebooks"
OUT = next((x for x in sys.argv[1:] if not x.startswith("--")), f"{NB}/cogntke_onecopy_molab.py")
nb = open(f"{NB}/cogntke_seed2_molab.py").read(); lib = open(f"{HERE}/lib_logcl.py").read()
def rep(a, b, n=1):
    global nb
    assert nb.count(a) == n, (nb.count(a), a[:90]); nb = nb.replace(a, b)
i = lib.index("def make_one_copy("); one = lib[i:lib.index("\n\ndef logcl_args", i)]
for a, b in (("def make_one_copy(repo, log):", "def make_one_copy_cogn(repo, log):"), ("in data/SMALL.", "in data/ICEWS14_one."),
             ('for x in ("ICEWS14", ONE_COPY))', 'for x in ("ICEWS14", "ICEWS14_one"))'), ('for f in ("stat.txt", "entity2id.txt", "relation2id.txt", "e-w-graph.txt"):', 'for f in ("entity2id.txt", "relation2id.txt"):')):
    assert one.count(a) == 1, a; one = one.replace(a, b)
one += '''

def extend_filter(data, path, log):
    """One-copy data only: their per-day answer filter also gets the true facts whose row was dropped."""
    n0 = sum(len(set(v)) for t in data.time_filter.values() for v in t.values())
    for n in ("valid", "test"):
        f = os.path.join(path, n + "_filter.txt")
        if not os.path.exists(f):
            return
        for s, r, o, t in np.loadtxt(f, dtype=np.int64).tolist():
            d = data.time_filter[data.time2id[str(t)]]
            d[(s, r)].append(o); d[(o, r + data.num_relation)].append(s)
    log(f"    answers added to the filter: {sum(len(set(v)) for t in data.time_filter.values() for v in t.values()) - n0}")

'''
rep("def run_cogn(", one + "\n\ndef run_cogn(")
rep("        T = HT(opts)\n        ev_orig", "        T = HT(opts)\n        extend_filter(T.data, opts.path, log)\n        ev_orig")
rep("    FD_REPO = ev.fetch_cogn(WORK, ev.log)\n", "    FD_REPO = ev.fetch_cogn(WORK, ev.log)\n    ev.make_one_copy_cogn(FD_REPO, ev.log)\n")
rep("CFG = dict(datasets=['ICEWS14'], seed=2, prefix=\"cogntke_seed2\")", "CFG = dict(datasets=['ICEWS14_one'], seeds=[0, 1], prefix=\"cogntke_onecopy\")")
rep('CFG.update(datasets=["ICEWS14"], prefix="cogntke_seed2_smoke")', 'CFG.update(prefix="cogntke_onecopy_smoke")')
rep('_units = [(_n, CFG["seed"]) for _n in CFG["datasets"]]', '_units = [(_n, _s) for _n in CFG["datasets"] for _s in CFG["seeds"]]')
i = nb.index('    # Test time-aware filtered MRR x100. CognTKE paper;'); j = nb.index('    _p2 = STORE._lpath("reports/REPORT.md")', i) if '    _p2 = STORE._lpath("reports/REPORT.md")' in nb else None
assert j, "report anchor"
nb = nb[:i] + r'''    _rows = ["| seed | MRR, authors' ranking | MRR, ties half | best epoch |", "|---|---|---|---|"]
    for _s in CFG["seeds"]:
        _r = STORE.read_json(f"results/cogntke_ICEWS14_one_seed{_s}.json")
        if _r:
            _rows.append(f"| {_s} | {100 * _r['test']['MRR']:.2f} | {100 * _r['ties_half']['test']['MRR']:.2f} | {_r['best_epoch']} |")
    REPORT = "# CognTKE, ICEWS14 with each event stored once\n\n" + "\n".join(_rows) + "\n\nLogCL as released, same data, seed 0: 41.45.\n"
''' + nb[j:]
i = nb.index("    # CognTKE reproduction with score dumps, seed 2: ICEWS14"); j = nb.index('    """)', i)
nb = nb[:i] + """    # CognTKE on ICEWS14 with each event stored once

    On the original ICEWS14, Re-Temp (48.04) and LogCL (48.87) are published above CognTKE (46.06). Both read the day's
    question list and CognTKE does not. This notebook trains CognTKE on the corrected data, where each event is stored once.

    **Two runs:** seeds 0 and 1, the authors' code and README command (20 epochs, best validation epoch).

    **Fixed before any result (run log #181):** the published order has reversed if released Re-Temp is below CognTKE on the
    corrected data and the by-day 95% interval of the difference excludes 0, for both CognTKE seeds. LogCL is the second case.

    **Time:** CognTKE took 51 minutes per seed on the original ICEWS14 on molab, so expect at most about 1 hour 45 minutes.
    Finished runs are skipped after a restart, and a stopped run resumes. Results: `hf://buckets/<bucket>/cogntke_onecopy/`.
    Needs the GPU. No buttons, no timers.
""" + nb[j:]
rep("# CognTKE reproduction with score dumps, seed 2: ICEWS14. Fully independent notebook.", "# CognTKE on ICEWS14 with each event stored once, seeds 0 and 1. Fully independent notebook.")
assert "cogntke_seed2" not in nb and "CFG['seed']" not in nb and 'CFG["seed"]' not in nb
open(OUT, "w").write(nb); print("written", OUT, len(nb.splitlines()))
