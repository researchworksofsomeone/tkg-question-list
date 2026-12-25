"""Witness-age curve m3(age) on all six benchmarks, full closure learner (closure_events run, per-question test RR)."""
import types, json, numpy as np
ev = types.ModuleType("ev"); exec(compile(open("work/dglcheck/lh/evlib.py").read(), "evlib", "exec"), ev.__dict__)
raw = "work/dglcheck/lh/age/raw"
out = {}
for name in ["ICEWS14", "ICEWS18", "ICEWS05-15", "YAGO", "WIKI", "GDELT"]:
    D = ev.load_dataset(raw, name); NR = D["NR"]
    allf = np.vstack([ev.with_inverse(D["splits"][k], NR) for k in ("train", "valid", "test")])
    te = ev.with_inverse(D["splits"]["test"], NR); te = te[np.argsort(te[:, 3], kind="stable")]
    allf = allf[np.argsort(allf[:, 3], kind="stable")]
    rr = np.load(f"work/dglcheck/lh/age/ev/{name}.npz")["test_full"]; assert len(rr) == len(te), (name, len(rr), len(te))
    # vectorised: last time of each (s,r,o) strictly before t
    key = (allf[:, 0].astype(np.int64) * (2 * NR) + allf[:, 1]) * D["NE"] + allf[:, 2]
    qk = (te[:, 0].astype(np.int64) * (2 * NR) + te[:, 1]) * D["NE"] + te[:, 2]
    o = np.lexsort((allf[:, 3], key)); K, T = key[o], allf[o, 3]
    lo = np.searchsorted(K, qk, "left"); hi = np.searchsorted(K, qk, "right")
    age = np.full(len(te), -1)
    for i in range(len(te)):
        if hi[i] > lo[i]:
            j = np.searchsorted(T[lo[i]:hi[i]], te[i, 3]) - 1    # last occurrence strictly before t
            if j >= 0:
                age[i] = te[i, 3] - T[lo[i] + j]
    m = age > 0
    steps = np.unique(np.diff(np.unique(allf[:, 3])))
    unit = int(steps.min())
    a = age[m] // unit
    bins = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
    idx = np.digitize(a, bins) - 1
    C = {bins[b]: (round(100 * float(rr[m][idx == b].mean()), 2), int((idx == b).sum())) for b in range(len(bins) - 1) if (idx == b).sum() >= 50}
    x = np.log2(np.maximum(a, 1)); y = rr[m]
    slope, icpt = np.polyfit(x, y, 1)
    out[name] = dict(time_unit=unit, w3_share=round(float(m.mean()), 3), w3_mrr=round(100 * float(y.mean()), 2),
                     curve=C, slope_per_doubling=round(100 * slope, 2), intercept=round(100 * icpt, 2))
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open("work/dglcheck/lh/age/age_all.json", "w"), indent=1)
