"""Seed-k copies of the Kaggle witness-transfer notebook (for the 3-seed Table 8). Everything is identical to the
seed-0 notebook that ran on Kaggle, except CFG['seed'] (question sampling, rule-confidence sample, LightGBM seeds) and
the bucket folder witness_transfer_seed{k}/, so the seeds can run at the same time on separate Kaggle sessions.
Usage: python3 build_wt_kaggle_seed.py SEED"""
import json, re, sys
ROOT = "."
S = int(sys.argv[1])
nb = json.load(open(f"{ROOT}/not_in_paper/notebooks/witness_transfer_kaggle.ipynb"))
P = f"witness_transfer_seed{S}"
def src(c): return "".join(c["source"])
def setsrc(c, s): c["source"] = s.splitlines(keepends=True)
n_cfg = 0
for c in nb["cells"]:
    s = src(c)
    s = s.replace("}/witness_transfer: write", "}/" + P + ": write").replace('"witness_transfer",', f'"{P}",').replace("witness_transfer/", f"{P}/").replace('STORE.listing("witness_transfer/exports")', f'STORE.listing("{P}/exports")')
    if "CFG = dict(wt.CFG)\n" in s:
        s = s.replace("CFG = dict(wt.CFG)\n", f"CFG = dict(wt.CFG)\nCFG['seed'] = {S}   # seed-{S} replicate (seed 0 = the first Kaggle run)\n", 1); n_cfg += 1
    setsrc(c, s)
assert n_cfg == 1, n_cfg
h = nb["cells"][0]
setsrc(h, src(h).replace("# Witness transfer — Kaggle version", f"# Witness transfer — Kaggle version, seed {S}", 1)
       .replace("**If the session stops**", f"**Seed {S}.** Identical to the seed-0 run except the random seed and its own bucket folder (`{P}/`), so it can run at the same time as the other seed on another Kaggle session. Measured on Kaggle for seed 0: about 4 to 5 hours in total (GDELT test pass 1.7 h).\n\n**If the session stops**", 1))
for c in nb["cells"]:
    assert '"witness_transfer"' not in src(c) and "witness_transfer/" not in src(c).replace(f"{P}/", ""), src(c)[:200]
for k, c in enumerate(nb["cells"]): c["id"] = f"wt{S}-cell-{k:02d}"
out = f"{ROOT}/not_in_paper/notebooks/witness_transfer_kaggle_seed{S}.ipynb"
json.dump(nb, open(out, "w"), indent=1)
print("built", out)
