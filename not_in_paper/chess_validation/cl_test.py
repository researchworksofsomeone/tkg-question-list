import os, sys, time
order = ["lib_core.py", "lib_stats.py", "lib_chess.py", "lib_env.py", "lib_chem.py", "lib_models.py", "lib_domains.py",
         "lib_units.py", "lib_analysis.py", "lib_report.py", "lib_candidates.py", "lib_closure.py"]
WC = "work/scratch/wc"
open("wc_lib.py", "w").write("\n\n".join(open(os.path.join(WC, f)).read() for f in order))
sys.path.insert(0, os.getcwd())
import numpy as np, wc_lib as wc
from types import SimpleNamespace
root = sys.argv[1]
DS = SimpleNamespace(pool=wc.load_arrays(os.path.join(root, "pool")))
DS.pool["rank"] = wc.block_ranks(np.asarray(DS.pool["block"]))
T = {k: np.asarray(v) for k, v in wc.load_arrays(os.path.join(root, "test_rand")).items()}
H = {k: np.asarray(v) for k, v in wc.load_arrays(os.path.join(root, "test_human")).items()}
for nblk in [int(x) for x in sys.argv[2].split(",")]:
    idx = np.where(DS.pool["rank"] < nblk)[0]
    t0 = time.time()
    L = wc.ClosureLearner().fit(wc._pool_chunks(DS, idx))
    t1 = time.time()
    for name, X in (("rand", T), ("human", H)):
        for arm, kw in (("full", {}), ("backoff", dict(use=("memory", "rules"), coarse="count")), ("memory", dict(use=("memory",)))):
            r, s = L.predict(X["S"], X["S2"], X["A"], **kw)
            ans = s >= 0
            print(nblk, name, arm, f"answered {ans.mean():.3f} acc_on_answered {r[ans].mean() if ans.any() else 0:.4f}",
                  {wc.SOURCE_NAMES[k]: (round(float((s == k).mean()), 3), round(float(r[s == k].mean()), 3) if (s == k).any() else None) for k in range(-1, 5)})
    print("fit s", round(t1 - t0, 1), "predict s", round(time.time() - t1, 1), "sym alive", [k for k, v in L.sym_alive.items() if v], "comp", L.comp_stats)
