import sys, pickle, json, numpy as np
sys.path.insert(0, "not_in_paper/age_regularity"); import lawr_cond as LC
DS = "ICEWS05-15"; W = pickle.load(open(f"W_{DS}.pkl", "rb"))
pos = {tuple(int(v) for v in k): i for i, k in enumerate(W["te"])}; N = len(W["te"])
E = pickle.load(open(f"work/dumps/closure_ensemble__arrays__ensemble_{DS}.pkl", "rb"))
ix = np.array([pos[tuple(int(v) for v in k)] for k in E["test_q"]]); assert len(np.unique(ix)) == N
M = {}
for k in range(4):
    r = np.zeros(N); r[ix] = E[f"test_seed{k}"]; M[f"ours_seed{k}"] = r
F = pickle.load(open(f"work/dumps/closure_experts__freqdiff__{DS}.pkl", "rb"))["test"]
r = np.zeros(N); r[ix] = 1 / F["frank"].astype(float); M["freqdiff"] = r; del F
Z = np.load("work/dumps/cogntke_0515_seed0__arrays__cogntke_ICEWS05-15_seed0_best.npz"); cq = Z["test_query"]
cix = np.array([pos.get(tuple(int(v) for v in k), -1) for k in cq]); print("cogntke matched", (cix >= 0).mean(), len(cq), N)
r = np.full(N, np.nan); r[cix[cix >= 0]] = 1 / Z["test_rank_ties_half"][cix >= 0]
miss = np.isnan(r); print("cogntke missing questions", miss.sum())
M["cogntke_ep20"] = np.nan_to_num(r)
res = LC.analyse(W, M, n_boot=300)
res["cogntke_missing"] = int(miss.sum()); res["cogntke_epoch"] = int(Z["epoch"])
json.dump(res, open(f"lawr_{DS}.json", "w"), indent=1, default=float)
for k in M: print(k, round(res[k]["MRR"], 2), [round(x, 2) for x in res[k]["slopes"]], [[round(a, 2), round(b, 2)] for a, b in res[k]["ci"]], {a: round(b, 4) for a, b in res[k]["cv_mse"].items()})
