"""Quick local measurement: closure learner (cells + ranker only; neural and graph cells off, to fit a CPU) on ICEWS14
vs ICEWS14-LH. Same config, same seed, same training days; only the history the cells read differs."""
import sys, json, time, types
ev = types.ModuleType("ev"); exec(compile(open("work/dglcheck/lh/evlib.py").read(), "evlib", "exec"), ev.__dict__)
raw = "work/dglcheck/lh/data/raw"
cfg = dict(seed=0, lam=0.03, window=7, hist_cap=5000, hop_k=30, n_cand=300, ranker_train_quantile=0.4, crossfit_folds=1,
           conf_queries=30000, ranker_queries=40000, trees=300, ranker_seeds=1, multi_seed_arms=["full"],
           neural=False, neural_refit=False, dim=500, epochs=100, graph=False, graph_dim=200, graph_k=3, graph_epochs=30,
           graph_refit_epochs=10, ckpt_every_min=10)
name = sys.argv[1]
t = time.time()
D = ev.load_dataset(raw, name)
S, A = ev.run_dataset(D, cfg, lambda m: print(m, flush=True), device="cpu", ck=None)
R = S["results"]
print("RESULT", name, json.dumps({k: {a: round(v["MRR"], 4) for a, v in R[k].items() if isinstance(v, dict) and "MRR" in v} for k in ("valid", "test")}),
      f"{(time.time() - t) / 60:.1f} min", flush=True)
json.dump(S, open(f"work/dglcheck/lh/age/quick_{name}.json", "w"), default=str)
ev.np.savez_compressed(f"work/dglcheck/lh/age/rr_{name}.npz", **{k: v for k, v in A.items() if not k.endswith("cand") and not k.endswith("cand_score")})
