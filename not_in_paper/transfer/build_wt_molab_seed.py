"""Seed-k copies of the molab witness-transfer notebook (3-seed Table 8). Identical to not_in_paper/notebooks/witness_transfer_molab.py
(the source the Kaggle seed-0 run was exported from) except CFG['seed'] and the bucket folder witness_transfer_seed{k}/.
Usage: python3 build_wt_molab_seed.py SEED"""
import re, sys
ROOT = "."
S = int(sys.argv[1]); P = f"witness_transfer_seed{S}"
s = open(f"{ROOT}/not_in_paper/notebooks/witness_transfer_molab.py").read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:70], s.count(a)); s = s.replace(a, b)
rep('"witness_transfer",', f'"{P}",')
rep("}/witness_transfer: write", "}/" + P + ": write")
rep('STORE.listing("witness_transfer/exports")', f'STORE.listing("{P}/exports")')
rep('"witness_transfer/exports/witness_transfer_results.zip"', f'"{P}/exports/witness_transfer_results.zip"')
rep("report and zip uploaded: witness_transfer/reports/REPORT.md, witness_transfer/exports/", f"report and zip uploaded: {P}/reports/REPORT.md, {P}/exports/")
rep("`hf://buckets/<bucket>/witness_transfer/`", f"`hf://buckets/<bucket>/{P}/`")
m = re.search(r"\n( *)CFG = dict\(wt\.CFG\)\n", s); ind = m.group(1)
rep(f"{ind}CFG = dict(wt.CFG)\n", f"{ind}CFG = dict(wt.CFG)\n{ind}CFG['seed'] = {S}   # seed-{S} replicate (seed 0 = the first run)\n")
rep("# No buttons, no time limit, no retries.", f"# Seed {S} replicate. No buttons, no time limit, no retries.")
rep("    **Compute.** CPU only.", f"    **Seed {S}.** Identical to the seed-0 run except the random seed (question sampling, rule-confidence sample, LightGBM seeds) and its own bucket folder `{P}/`, so it can run at the same time as the other seeds on another machine. Seed 0 measured on a 4-core Kaggle CPU: about 4-5 h in total (phase A 22 min, phase B 2.3 h of which GDELT 1.7 h).\n\n    **Compute.** CPU only.")
left = [l for l in s.splitlines() if re.search(r"witness_transfer(?!_seed|_results|_molab|_kaggle)", l) and "def " not in l]
assert not left, left
out = f"{ROOT}/not_in_paper/notebooks/witness_transfer_seed{S}_molab.py"
open(out, "w").write(s)
print("built", out)
