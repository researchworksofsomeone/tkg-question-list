# Real-settings run of the notebook's run_dataset on one dataset, CPU (graph cell + ComplEx cell + cells + arbiter).
import sys, json, time, numpy as np, torch
torch.set_num_threads(4)
ns = {}
exec(compile(open("lib_events.py").read() + "\n" + open("lib_regcn.py").read(), "lib", "exec"), ns)
name, raw = sys.argv[1], sys.argv[2]
D = ns["load_dataset"](raw, name)
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
cfg = dict(seed=0, lam=0.03, window=7, hist_cap=5000, hop_k=30, n_cand=300, ranker_train_quantile=0.75,
           conf_queries=60000, ranker_queries=12000, trees=400, ranker_seeds=1, multi_seed_arms=["full"],
           neural=True, neural_refit=True, dim=200, epochs=40,
           graph=True, graph_dim=200, graph_k=3, graph_epochs=int(sys.argv[3]), graph_refit_epochs=int(sys.argv[4]))
S, A = ns["run_dataset"](D, cfg, log)
json.dump(S, open(f"real_{name}.json", "w"), indent=1)
for a, v in S["results"]["test"].items():
    print(a, round(v, 4) if isinstance(v, float) else (round(v["MRR"], 4), {k: round(x["MRR"], 3) for k, x in v.get("slices", {}).items()}))
print({k: round(v) for k, v in S["timing"].items()})
