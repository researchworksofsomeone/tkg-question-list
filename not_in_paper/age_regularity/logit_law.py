import json, numpy as np
from scipy.optimize import least_squares
d = json.load(open("not_in_paper/age_regularity/age_all.json"))
lin = lambda p, x: p[0] - p[1] * x
logi = lambda p, x: 100 / (1 + np.exp(-(p[0] - p[1] * x)))
def fit(f, x, y, w, p0):
    return least_squares(lambda p: np.sqrt(w) * (f(p, x) - y), p0).x
for ds, v in d.items():
    c = v["curve"]; a = np.array([float(k) for k in c]); y = np.array([c[k][0] for k in c]); n = np.array([c[k][1] for k in c], float)
    o = np.argsort(a); a, y, n = a[o], y[o], n[o]; x = np.log2(a)
    if len(a) < 4: print(ds, "bins", len(a)); continue
    res = {}
    for name, f, p0 in (("linear", lin, [90, 5]), ("logistic", logi, [2, 0.3])):
        p = fit(f, x, y, n, p0); rm = np.sqrt(np.average((f(p, x) - y) ** 2, weights=n))
        h = len(a) // 2; ph = fit(f, x[:h], y[:h], n[:h], p0); ex = np.sqrt(np.average((f(ph, x[h:]) - y[h:]) ** 2, weights=n[h:]))
        res[name] = (rm, ex, p)
    print(f"{ds:10s} bins={len(a):2d}  in-sample RMSE lin {res['linear'][0]:.2f} logi {res['logistic'][0]:.2f} | "
          f"extrapolate 2nd half lin {res['linear'][1]:.2f} logi {res['logistic'][1]:.2f} | logi gamma(ln-odds/doubling) {res['logistic'][2][1]:.3f}")
    if ds == "GDELT": print("   GDELT curve:", [(int(aa), yy) for aa, yy in zip(a, y)])
