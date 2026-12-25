import sys, pickle, json, glob, numpy as np
sys.path.insert(0, "not_in_paper/age_regularity"); import lawr_cond as LC
W = pickle.load(open("W_GDELT.pkl", "rb"))
O = [pickle.load(open(f"work/dumps/closure_ablation__arrays__abl_GDELT_seed{k}.pkl", "rb"))["test_full"].astype(float) for k in range(4)]
Fs = sorted(glob.glob("work/dumps/bestofk_audit__arrays__freqdiff_GDELT_seed*.npz"))
F = [1 / np.load(f)["FR"][0].astype(float) for f in Fs]
M = {"ours_seed0": O[0], "ours_mean4": np.mean(O, 0), "freqdiff_seed1": F[Fs.index([f for f in Fs if f.endswith("seed1.npz")][0])], "freqdiff_mean4": np.mean(F, 0)}
res = LC.analyse(W, M, n_boot=300)
res["seed_mrr"] = {"ours": [100 * o.mean() for o in O], "freqdiff": {f.rsplit("_", 1)[1][:-4]: 100 * x.mean() for f, x in zip(Fs, F)}}
json.dump(res, open("lawr_GDELT.json", "w"), indent=1, default=float)
print(json.dumps(res["share"])); print(res["seed_mrr"])
for k in M: print(k, round(res[k]["MRR"], 2), {a: round(b, 2) for a, b in res[k]["level_mrr"].items()}, [round(x, 2) for x in res[k]["slopes"]], [[round(a, 2), round(b, 2)] for a, b in res[k]["ci"]], {a: round(b, 4) for a, b in res[k]["cv_mse"].items()}, flush=True)
