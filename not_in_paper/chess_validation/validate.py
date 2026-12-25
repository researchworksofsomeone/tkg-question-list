# Validates the candidate-test instruments on the offline chess stand-in: (a) NULL errors (random, unrelated to any
# feature) must not pass; (b) PLANTED errors (made to depend on the candidate's variable) must pass. Real models are
# replaced by synthetic error labels; everything else (data, keys, features, regressions) is the notebook's code.
import os, sys, json, time, importlib.util, copy
import numpy as np
WC = "work/scratch/wc"
WCT = os.environ.get("VAL_WCT", "work/scratch/wct")
order = ["lib_core.py", "lib_stats.py", "lib_chess.py", "lib_env.py", "lib_chem.py", "lib_models.py", "lib_domains.py",
         "lib_units.py", "lib_analysis.py", "lib_report.py", "lib_candidates.py"]
open("wc_lib.py", "w").write("\n\n".join(open(os.path.join(WC, f)).read() for f in order))
sys.path.insert(0, os.getcwd())
import wc_lib as wc
cfg = json.load(open(os.environ.get("VAL_CFG", os.path.join(WCT, "test_cfg.json"))))
base_nb = open(os.environ.get("VAL_NB", os.path.join(WCT, "nb.py"))).read()
# full CFG: take the notebook's dict and merge the override
ns = {}
src = base_nb[base_nb.index("    CFG = dict("):base_nb.index("    def _merge(a, b):")]
exec("import os, json\n" + "\n".join(l[4:] for l in src.splitlines()), ns)
CFG = ns["CFG"]
def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict): merge(a[k], v)
        else: a[k] = v
merge(CFG, cfg)
CFG["candidates"].update(n_boot=60, min_items=int(os.environ.get("VAL_MIN", 300)))
work = os.environ.get("VAL_WORK", os.path.join(WCT, "work3"))
store = wc.Store(work, local_dir=os.environ.get("VAL_BUCKET", os.path.join(WCT, "bucket3")), prefix="witness_closure")
ctx = wc.make_ctx(work, CFG, store, "validator", time.time() + 3600, 1)
system = sys.argv[1] if len(sys.argv) > 1 else "standard"
DS = wc.get_ds(ctx, "chess", system)
sizes = wc.planned_sizes(CFG, "chess", system)
vsize = CFG["chess"]["verdict_size"]
T = DS.tests["test_rand"]
F, tk = wc.chess_raw_keys(T["S"], T["A"])
rng = np.random.default_rng(5)

def ev_from(prob):
    EV = {}
    for size in sizes:
        for seed in CFG["seeds"]["S"]:
            b = (rng.random(len(prob[size])) < prob[size][...]).astype(np.uint8)
            EV[("S", size, seed)] = {t: dict(bin=b if t == "test_rand" else np.zeros(len(DS.tests[t]["block"]), np.uint8),
                                             err=b.astype(np.float32)) for t in DS.tests}
    return EV

sig = lambda z: 1 / (1 + np.exp(-z))
res = {}
null = {s: np.full(len(tk), 0.5) for s in sizes}
D = wc.DOMAINS["chess"]
# planted features per size
plant = {"orbit": {}, "diversity": {}, "closure": {}, "holonomy": {}}
kappa = wc.holonomy_items(ctx, T["S"], T["A"], system)
for s in sizes:
    idx = wc.subset_idx(D, DS, s)
    P = wc.chess_pool_keys(DS, idx)
    w = wc._count_lookup(P["key"], wc.map_keys(F, wc.SYM_TRUE))
    plant["orbit"][s] = sig(1.0 - 1.5 * np.log1p(w))
    tr = np.asarray(DS.pool["pat"])[np.sort(idx)]
    d = wc.diversity_features(tr, np.asarray(T["pat"]))
    _z = np.log1p(d).sum(1); plant["diversity"][s] = sig(-0.5 - 1.0 * (_z - _z.mean()) / (_z.std() + 1e-9))
    trF, _ = wc.chess_raw_keys(DS.pool["S"][np.sort(idx)], DS.pool["A"][np.sort(idx)])
    dep = wc.closure_depth(trF, F)
    plant["closure"][s] = sig(1.0 - 2.5 * np.where(dep > 0, 1 / np.maximum(dep, 1), 0))
    plant["holonomy"][s] = sig(-1.0 + 3.0 * np.nan_to_num(kappa))
for name in ("orbit", "diversity", "closure", "holonomy"):
    for arm, prob in (("null", null), ("planted", plant[name])):
        verdicts = []
        for rep in range(int(os.environ.get("REPS", 5))):
            r = getattr(wc, "t_" + name)(ctx, DS, ev_from(prob), sizes, vsize)
            verdicts.append(r["pass_"] if name != "orbit" else r["model"]["pass_"])
        res[f"{name}/{arm}"] = verdicts
        print(name, arm, verdicts, flush=True)
json.dump(res, open(f"validate_{system}.json", "w"), indent=1)
