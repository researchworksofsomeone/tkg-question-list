# Resume test for run_dataset: an uninterrupted run vs a run killed repeatedly (fresh work folder each time, so every
# checkpoint must come back from the bucket). Usage: python tr.py <mode: plain|ck> <work> <bucket> <out.npz>
import sys, os, time, json, numpy as np, torch
torch.set_num_threads(1)
EV = "work/scratch/ev"
ns = {}
src = open(f"{EV}/lib_core.py").read() + "\n" + open(f"{EV}/lib_events.py").read() + "\n" + open(f"{EV}/lib_regcn.py").read()
exec(compile(src, "lib", "exec"), ns)
mode, work, bucket, outp = sys.argv[1:5]
D = ns["load_dataset"]("work/scratch/regcn_data", "ICEWS14")
for k in ("valid", "test"):
    D["splits"][k] = D["splits"][k][::15]
cfg = dict(seed=0, lam=0.03, window=7, hist_cap=5000, hop_k=30, n_cand=300, ranker_train_quantile=0.75,
           conf_queries=3000, ranker_queries=800, trees=30, ranker_seeds=2, multi_seed_arms=["full"],
           neural=True, neural_refit=True, dim=16, epochs=6, graph=True, graph_dim=16, graph_k=2, graph_epochs=3,
           graph_refit_epochs=2)
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
ck = None
if mode == "ck":
    store = ns["Store"](work, "", "", prefix="closure_events_test", local_dir=bucket)
    ck = ns["PhaseCkpt"](store, "ICEWS14", cfg, every_min=0.05, log=log)   # a save every 3 s
S, A = ns["run_dataset"](D, cfg, log, ck=ck, progress_every=100)
np.savez(outp, **A)
print("DONE", json.dumps({a: round(v["MRR"], 6) for a, v in S["results"]["test"].items() if isinstance(v, dict)}),
      "resumed_from", S.get("resumed_from_step"))
