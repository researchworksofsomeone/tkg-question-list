"""Smoke 3: numerical checks of the three new laws (#36-#38). CPU, seconds.
A  shifted witness-tail scaling law: uncovered test mass ~ n^-(gamma - 1/a)
B  symmetry falsification law: closed forms for P(cell unfalsified) and the three-timescale error curve
C  witness diversity: Bayes trust in a symmetry depends on the number of DISTINCT sub-patterns witnessed"""
import numpy as np, json
out = {}
# ---- A
R = np.arange(1, 20_000_001, dtype=np.float64)
rows = []
for a in (1.5, 2.0, 3.0):
    p = R ** -a; p /= p.sum()
    for g in (0.8, 1.0, 1.3):
        if a * g <= 1.05: continue
        nu = p ** g; nu /= nu.sum()
        ns = np.array([1e3, 3e3, 1e4, 3e4, 1e5])
        U = np.array([(nu * np.exp(n * np.log1p(-p))).sum() for n in ns])
        slope = -np.polyfit(np.log(ns), np.log(U), 1)[0]
        rows.append(dict(a=a, gamma=g, predicted=g - 1 / a, measured=round(float(slope), 4)))
out["A_scaling"] = rows
# ---- B
rng = np.random.default_rng(0)
F_maj, F_min = 2000, 5
mu_maj = np.full(F_maj, 0.9 / F_maj); mu_min = np.full(F_min, 0.001 / F_min)   # rest of mass lies outside the cell
m_maj, m_min, Y = mu_maj.sum(), mu_min.sum(), 3
muf = mu_maj[0]
rowsB = []
for n in (3, 30, 300, 3000, 30000, 300000):
    T = 200_000
    k_f = rng.poisson(n * muf, T) > 0
    k_same = rng.poisson(n * (m_maj - muf), T) > 0
    k_oth = rng.poisson(n * m_min, T) > 0
    guess = 1 - 1 / Y
    err = np.where(k_f, 0.0, np.where(~k_oth, np.where(k_same, 0.0, guess), np.where(k_same, guess, 1.0)))
    a_, b_ = n * (m_maj - muf), n * m_min
    form = np.exp(-n * muf) * (np.exp(-a_ - b_) * guess + (1 - np.exp(-b_)) * np.exp(-a_) + (1 - np.exp(-b_)) * (1 - np.exp(-a_)) * guess)
    unf_mc = np.mean(~(k_oth & (k_same | k_f)))
    unf_form = np.exp(-n * m_min) + np.exp(-n * m_maj) - np.exp(-n * (m_maj + m_min))
    rowsB.append(dict(n=n, err_mc=round(float(err.mean()), 4), err_formula=round(float(form), 4),
                      fine_only=round(float(np.exp(-n * muf) * guess), 4),
                      unfalsified_mc=round(float(unf_mc), 4), unfalsified_formula=round(float(unf_form), 4)))
out["B_falsification"] = rowsB
# ---- C
rho, pv = 0.6, np.array([0.7, 0.2, 0.1])
rowsC = []
for d in (1, 2, 3, 5, 8):
    T = 400_000
    sym = rng.random(T) < rho
    first = rng.choice(3, T, p=pv)
    others = rng.choice(3, (T, d), p=pv)
    outc = np.where(sym[:, None], first[:, None], others)       # outcomes of d witnessed sub-patterns
    new = np.where(sym, first, rng.choice(3, T, p=pv))          # outcome of an unwitnessed sub-pattern
    agree0 = (outc == 0).all(1)
    post_mc = sym[agree0].mean()
    post_f = rho / (rho + (1 - rho) * pv[0] ** (d - 1))
    err_mc = (new[agree0] != 0).mean()
    err_f = (1 - post_f) * (1 - pv[0])
    rowsC.append(dict(d=d, trust_mc=round(float(post_mc), 4), trust_formula=round(float(post_f), 4),
                      err_mc=round(float(err_mc), 4), err_formula=round(float(err_f), 4)))
out["C_diversity"] = rowsC
json.dump(out, open(__file__.replace(".py", "_result.json"), "w"), indent=1)
for k, v in out.items():
    print(k); [print("  ", r) for r in v]
