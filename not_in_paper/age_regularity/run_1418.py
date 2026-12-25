import sys, pickle, json, numpy as np
sys.path.insert(0, "not_in_paper/age_regularity"); import lawr_cond as LC
DS = sys.argv[1]; W = pickle.load(open(f"W_{DS}.pkl", "rb"))
pos = {tuple(int(v) for v in k): i for i, k in enumerate(W["te"])}; N = len(W["te"])
E = pickle.load(open(f"work/dumps/closure_ensemble__arrays__ensemble_{DS}.pkl", "rb"))
ix = np.array([pos[tuple(int(v) for v in k)] for k in E["test_q"]]); assert len(np.unique(ix)) == N
M = {}
r = np.zeros(N); r[ix] = E["test_seed0"]; M["ours_seed0"] = r
F = pickle.load(open(f"work/dumps/closure_experts__freqdiff__{DS}.pkl", "rb"))["test"]
r = np.zeros(N); r[ix] = 1 / F["frank"].astype(float); M["freqdiff"] = r; del F
if DS == "ICEWS14":
    Z = np.load("work/dumps/cogntke_seed2__arrays__cogntke_ICEWS14_seed2_best.npz"); cq = Z["test_query"].copy(); cq[:, 3] -= 1
    cix = np.array([pos.get(tuple(int(v) for v in k), -1) for k in cq]); assert (cix >= 0).all() and len(np.unique(cix)) == N
    r = np.zeros(N); r[cix] = 1 / Z["test_rank_ties_half"]; M["cogntke_seed2"] = r
res = LC.analyse(W, M, n_boot=300)
json.dump(res, open(f"lawr_{DS}.json", "w"), indent=1, default=float)
for k in M: print(DS, k, round(res[k]["MRR"], 2), [round(x, 2) for x in res[k]["slopes"]], [[round(a, 2), round(b, 2)] for a, b in res[k]["ci"]], {a: round(b, 4) for a, b in res[k]["cv_mse"].items()}, flush=True)
