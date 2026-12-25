"""Builds the one library of the consolidated notebook from the libraries of the notebooks that ran.
base  = CognTKE 05-15 notebook library (newest; contains the closure learner, FreqDiff driver, expert arbiter, CognTKE)
+ the NADEx section of the NADEx notebooks, + the witness-level and seed-ensemble section of the ensemble notebooks,
+ the full arm set of the first closure_events run (ablations). Usage: python3 merge_lib.py <dir with lib_*.py> <out>"""
import ast, sys, os
src_dir, out = sys.argv[1], sys.argv[2]
rd = lambda n: open(os.path.join(src_dir, n)).read()
cogn, nadex, ens, events = rd("lib_cogn.py"), rd("lib_nadex.py"), rd("lib_ens.py"), rd("lib_events.py")
cl, nl, el = cogn.splitlines(), nadex.splitlines(), ens.splitlines()
assert cl[:1803] == nl[:1803], "base of the CognTKE and NADEx libraries differs"
def section(lines, start_marker, end=None):
    i = next(k for k, l in enumerate(lines) if l.startswith(start_marker))
    return lines[i:end]
nad = section(nl, "# ---------------------------------------------------------------------------------------------------- NADEx as a cell")
ensw = section(el, "# ------------------------------------------------------------------------------------------- witness levels (#78)")
ens_txt = "\n".join(ensw)
n_rr = ens_txt.count("_rr(")
ens_txt = ens_txt.replace("def _rr(U, sc, o,", "def _rr_set(U, sc, o,").replace("_rr(", "_rr_set(")
assert ens_txt.count("_rr_set(") == n_rr and n_rr >= 4
# the full arm set of the first run (closure_events): ablations switch these feature groups off
t = ast.parse(events)
arms_all = next(ast.get_source_segment(events, n) for n in t.body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ARMS")
arms_all = arms_all.replace("ARMS = {", "ARMS_ALL = {", 1)
lib = cogn
old_arms = 'ARMS = {"full": [], "no_neural": ["neural", "neural_top50", "graph", "graph_top50"]}   # probe: data-volume test'
assert lib.count(old_arms) == 1
lib = lib.replace(old_arms, arms_all + '\nDEFAULT_ARMS = ["full", "no_neural"]   # the main runs; the ablation run sets cfg["arms"]\n'
                  'ARMS = {a: ARMS_ALL[a] for a in DEFAULT_ARMS}')
old_dump = "DUMP_CANDIDATES = False   # not needed here: only the MRR per seed is reported"
assert lib.count(old_dump) == 1
lib = lib.replace(old_dump, 'DUMP_CANDIDATES = False   # default; a run that needs the candidate dumps sets cfg["dump_candidates"]')
old_head = '''    import lightgbm as lgb
    rng = np.random.default_rng(cfg["seed"])
    t_start = time.time()
    M = EventCells('''
assert lib.count(old_head) == 1
lib = lib.replace(old_head, '''    import lightgbm as lgb
    ARMS = {a: ARMS_ALL[a] for a in cfg.get("arms", DEFAULT_ARMS)}          # arms fitted by this run
    DUMP_CANDIDATES = bool(cfg.get("dump_candidates", False))               # per-question candidates and scores
    rng = np.random.default_rng(cfg["seed"])
    t_start = time.time()
    M = EventCells(''')
lib = lib.rstrip("\n") + "\n\n\n" + "\n".join(nad).rstrip("\n") + "\n\n\n" + ens_txt.rstrip("\n") + "\n"
assert "'''" not in lib
ast.parse(lib)
open(out, "w").write(lib)
print("merged library:", len(lib.splitlines()), "lines")

# One kernel now runs three external code bases (FreqDiff, NADEx, CognTKE) that share module names (main, utils,
# regcn, ...). Before each of them runs, every module loaded from another code base is dropped and the other code
# bases leave sys.path, so each run imports its own files exactly as it did in its own notebook.
ISOLATE = '''

# ------------------------------------------------------------------------------------- isolation of external code
def isolate_external(roots, log=None):
    """Drop modules loaded from any folder in `roots` and remove those folders from sys.path."""
    roots = [os.path.abspath(r) for r in roots if r]
    n = 0
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None) or ""
        if f and any(os.path.abspath(f).startswith(r + os.sep) for r in roots):
            del sys.modules[name]
            n += 1
    if "main" in sys.modules and not getattr(sys.modules["main"], "__file__", None):
        del sys.modules["main"]
    sys.path[:] = [p for p in sys.path if not any(os.path.abspath(p) == r or os.path.abspath(p).startswith(r + os.sep)
                                                 for r in roots)]
    if log:
        log(f"    isolation: {n} modules of other code bases dropped")
    return n
'''
lib = open(out).read().rstrip("\n") + "\n" + ISOLATE
ast.parse(lib)
open(out, "w").write(lib)
print("with isolation helper:", len(lib.splitlines()), "lines")
