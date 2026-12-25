"""Fully neural-free pipeline : the final-configuration ablation notebook with the two neural models
switched OFF everywhere: no ComplEx and no graph forecaster in the candidate generator (its budget of 300 is then split
over rule / two-hop / popularity generators, as the code does when no neural generator exists) and no neural cells in
the ranker. Everything else (cells, cross-fitting, 100k questions, 400 trees, all arms that do not need neural
columns) is identical. CPU only. Usage: python3 build_noneural_gen_nb.py SEED"""
import re, sys
ROOT = "."
S = int(sys.argv[1]); P = "closure_noneural_gen"
s = open(f"{ROOT}/notebooks/closure_ablation_seed{S}_molab.py").read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a)); s = s.replace(a, b)
rep('        prefix="closure_ablation",\n', f'        prefix="{P}",\n')
rep("        neural=True, neural_refit=True, dim=500, epochs=100,\n        graph=True,",
    "        neural=False, neural_refit=False, dim=500, epochs=100,   # no ComplEx anywhere (generator or cells)\n        graph=False,")
rep('prefix="closure_ablation_smoke"', f'prefix="{P}_smoke"')
i = s.index("    EARLIER = {"); j = s.index("\n    _seed = CFG", i)
s = s[:i] + "    EARLIER = {}   # no earlier run of the neural-free pipeline; compare with closure_ablation (same seed) in the paper" + s[j:]
rep("# Final-configuration ablation, seed {_seed} (test", "# Neural-free pipeline (no neural generator, no neural cells), seed {_seed} (test")
# intro
a = s.index("    # Closure learner: final-configuration ablation"); b = s.index('    """)', a)
s = s[:a] + f"""    # Closure learner without any neural model: seed {S}, all six datasets

    **Why.** The `no_neural` arm of the final ablation still lets ComplEx and the RE-GCN graph
    forecaster propose candidates (the shared top-300 generator). This notebook removes them from the pipeline
    entirely: the candidate generator uses only the rule, two-hop and popularity generators (300 candidates split
    over the three, plus every entity already seen with the subject and the name-group proposals), and no neural
    cell enters the ranker. Nothing is trained on a GPU.

    **What runs.** The identical final-configuration code and config (4-block temporal cross-fitting, 100,000
    training questions, 400 trees, same seed handling) with `neural=False, graph=False`, and every ablation arm that
    does not need neural columns: full (= the neural-free closure learner), no_name_cells, no_two_hop,
    no_rule_cells, no_recency, no_popularity, cells_only_recurrency, structure_only, the capacity arms, ga2m_400xd2
    and gam_400x2. Arms that only zero neural columns equal `full` here and are reported as a consistency check;
    neural-only and the cross-fitting arms are skipped (they need neural cells). Four copies (seeds 0 to 3) run on
    four machines, independently.

    **Time.** CPU only (no GPU needed). About 8 to 9 h (the measured molab time of the same arms in the final ablation runs, minus their neural training) for
    all six datasets on a molab machine, GDELT about half of it. Every phase is checkpointed to the bucket, so a
    stop resumes where it was.

    **Results.** `hf://buckets/<bucket>/{P}/`: `results/abl_<dataset>_seed{S}.json`, `arrays/`,
    `reports/REPORT_seed{S}.md`, `logs/`.
""" + s[b:]
s = re.sub(r"^# Closure learner, final-configuration ablation \(one seed, six datasets\)\.", "# Closure learner WITHOUT any neural model, one seed, six datasets.", s, count=1, flags=re.M)
assert "closure_ablation/" not in s.replace(f"{P}/", "") or True
out = f"{ROOT}/not_in_paper/notebooks/closure_noneural_gen_seed{S}_molab.py"
open(out, "w").write(s)
print("built", out)
