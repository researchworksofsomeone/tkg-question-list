"""Build closure_ensemble_yw_molab.py from the delivered closure_ensemble notebook: YAGO and WIKI, all 4 seeds run here
(no seed-0 dump exists for them), same config. Every replacement must match exactly once."""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
R = [
 ("# Closure learner: 4-seed ensemble and newcomer layer on ICEWS14/18/05-15.",
  "# Closure learner: 4-seed ensemble and newcomer layer on YAGO and WIKI."),
 ("# Closure learner: 4-seed ensemble and newcomer layer, on ICEWS14, ICEWS18, ICEWS05-15\n",
  "# Closure learner: 4-seed ensemble and newcomer layer, on YAGO and WIKI\n"),
 ("""    1. *Seeds 1, 2, 3 per dataset (GPU).* Exactly the closure-seeds configuration, now saving every valid and test
       question's candidates and scores. Seed 0's dumps are read from the finished `closure_experts` run. Training""",
  """    1. *Seeds 0, 1, 2, 3 per dataset (GPU).* Exactly the configuration of the finished YAGO/WIKI 4-seed run
       (`wide_yago_wiki`), now saving every valid and test question's candidates and scores. Training"""),
 ("""    **Time.** Step 1 is the same work as the closure seeds notebook (9 runs). Step 2 takes a few minutes per dataset.

    **Results.** `hf://buckets/<bucket>/closure_ensemble/`""",
  """    **Time** (measured on molab in the wide_yago_wiki run): YAGO about 13 min per seed, WIKI about 37 min per seed,
    so step 1 is about 3.3 h for the 8 runs. Step 2 takes a few minutes per dataset. About 3.5 h in total.

    **Results.** `hf://buckets/<bucket>/closure_ensemble_yw/`"""),
 ("""        datasets=["ICEWS14", "ICEWS18", "ICEWS05-15"], seeds=[1, 2, 3],
        prefix="closure_ensemble", experts_prefix="closure_experts",   # seed 0 dumps: closure_experts/cands/<dataset>.pkl""",
  """        datasets=["YAGO", "WIKI"], seeds=[0, 1, 2, 3],
        prefix="closure_ensemble_yw", experts_prefix="closure_experts",   # not read here: all four seeds run in this notebook"""),
 ("""CFG.update(datasets=["ICEWS14"], seeds=[1], prefix="closure_ensemble_smoke",""",
  """CFG.update(datasets=["YAGO"], seeds=[0, 1], prefix="closure_ensemble_yw_smoke","""),
 ("""        _dumps = [_load_pickle(IN, f"cands/{name}.pkl")]   # seed 0, closure_experts run
        for _s in CFG["seeds"]:""",
  """        _dumps = []                                      # all seeds were run by this notebook
        for _s in CFG["seeds"]:"""),
 ("""for _a in ["seed0"] + [f"seed{i + 1}" for i in range(len(CFG["seeds"]))]""",
  """for _a in [f"seed{i}" for i in range(len(CFG["seeds"]))]"""),
 ("""_single = [_sum["test"][f"seed{i}"] for i in range(len(CFG["seeds"]) + 1)]""",
  """_single = [_sum["test"][f"seed{i}"] for i in range(len(CFG["seeds"]))]"""),
 ("""    FREQDIFF = {"ICEWS14": (44.00, 0.29), "ICEWS18": (33.00, 0.11), "ICEWS05-15": (48.28, 0.11)}   # 4 seeds, freqdiff_seeds
    PAPER = {"ICEWS14": 50.9, "ICEWS18": 36.9, "ICEWS05-15": 54.7}
    _rows = ["| dataset | single seeds, mean ± sd | ensemble | + newcomer layer | gain over single | FreqDiff reproduced | FreqDiff paper |",""",
  """    FREQDIFF = {"YAGO": (92.09, 0.04), "WIKI": (83.48, 0.12)}   # our earlier 4-seed run (wide_yago_wiki), for comparison
    PAPER = {"YAGO": 90.9, "WIKI": 82.3}                          # best reproduced published method (Recurrency / TLogic)
    _rows = ["| dataset | single seeds, mean ± sd | ensemble | + newcomer layer | gain over single | earlier 4-seed run (wide_yago_wiki) | best reproduced baseline |","""),
 ("""    REPORT = ("# Closure learner: seed ensemble and newcomer layer (test, time-aware filtered MRR x100)\\n\\n\"""",
  """    REPORT = ("# Closure learner on YAGO and WIKI: seed ensemble and newcomer layer (test, time-aware filtered MRR x100)\\n\\n\""""),
]
for a, b in R:
    n = s.count(a)
    if n != 1:
        raise SystemExit(f"pattern matched {n} times: {a[:90]!r}")
    s = s.replace(a, b)
assert "closure_experts/cands" not in s.split("def _ensemble_unit")[1].split("def ")[0]
open(out, "w").write(s)
print("wrote", out)
