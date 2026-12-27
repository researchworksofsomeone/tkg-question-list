"""RE-GCN in TransFIR's evaluation setting beside TransFIR with and without the day's question list, from the saved per-question ranks.

    python experiments/regcn/compare_transfir.py

Runs: results/history_only/regcn/regcn_<dataset>_seed<k>.npz (RE-GCN, which never sees the list) and transfir_own*_ in
results/list_controls/transfir/. Scores: MRR x100 on new entities (a question counts if its subject or answer appears on no earlier day),
no filter, ties counted half. Intervals: 4,000 resamples of whole test days, after averaging the seeds of a model per question."""
import glob, json
import numpy as np

H, L = "results/history_only/regcn/", "results/list_controls/transfir/"
for data, setting, published in (("ICEWS14", "own", 11.75), ("ICEWS18", "own18", 9.47)):
    files = {"RE-GCN": sorted(glob.glob(f"{H}regcn_{data}_seed*.npz")), "TransFIR with the list": sorted(glob.glob(f"{L}transfir_{setting}_released_seed*.npz")),
             "TransFIR without it": sorted(glob.glob(f"{L}transfir_{setting}_strict_seed*.npz"))}
    z = {k: [np.load(f) for f in v] for k, v in files.items()}; q = z["RE-GCN"][0]["test_question"]; new = z["RE-GCN"][0]["test_new"].astype(bool)
    for a in sum(z.values(), []): assert np.array_equal(a["test_question"], q) and np.array_equal(a["test_new"].astype(bool), new)
    day = np.unique(q[:, 3], return_inverse=True)[1]; T = day.max() + 1; draw = np.random.default_rng(0).integers(0, T, (4000, T)); n = np.bincount(day[new], minlength=T)[draw].sum(1)
    ci = lambda v: np.percentile(np.bincount(day[new], v[new], T)[draw].sum(1) / n, [2.5, 97.5])
    mean = {}; print(f"\n{data}: {new.sum()} questions with a new entity, of {len(new)}")
    for k, runs in z.items():
        s = [100 / a["test_rank"].astype(float) for a in runs]; mean[k] = np.mean(s, 0)
        print(f"  {k:24s}{mean[k][new].mean():6.2f} [%.2f, %.2f]   seeds {', '.join(f'{v[new].mean():.2f}' for v in s)}   all questions {mean[k].mean():.2f}" % tuple(ci(mean[k])))
    own = [100 * json.load(open(f[:-4] + ".json"))["test_own_choice"]["new"]["half_mrr"] for f in files["RE-GCN"]]
    print("  RE-GCN at the epoch with the best validation MRR over all questions:", ", ".join(f"{v:.2f}" for v in own))
    print(f"  RE-GCN minus its published score {published}: {mean['RE-GCN'][new].mean() - published:+.2f}")
    for a, b in (("TransFIR with the list", "RE-GCN"), ("RE-GCN", "TransFIR without it")):
        d = mean[a] - mean[b]; print(f"  {a} minus {b}: {d[new].mean():+.2f} [%.2f, %.2f]" % tuple(ci(d)))
