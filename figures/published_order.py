"""The 17 pairs of Figure 2 with the baselines' published scores in place of our reruns. Means over the seeds we trained."""
L = {("LogCL", "ICEWS14"): (46.85, 38.94), ("LogCL", "ICEWS18"): (35.42, 29.90), ("Re-Temp", "ICEWS14"): (47.67, 39.89), ("Re-Temp", "ICEWS18"): (35.66, 30.58),
     ("Re-Temp", "ICEWS05-15"): (56.19, 45.04), ("Re-Temp", "GDELT"): (24.94, 19.90), ("DyHist", "ICEWS14"): (49.54, 42.24)}
P = {"CognTKE": {"ICEWS14": 46.06, "ICEWS05-15": 53.13}, "FreqDiff": {"ICEWS14": 50.9, "ICEWS18": 36.9, "ICEWS05-15": 54.7, "GDELT": 25.0},
     "NADEx": {"ICEWS14": 49.03, "ICEWS18": 36.84, "ICEWS05-15": 52.17}}
R = {"CognTKE": {"ICEWS14": 45.85, "ICEWS05-15": 50.91}, "FreqDiff": {"ICEWS14": 44.00, "ICEWS18": 33.00, "ICEWS05-15": 48.28, "GDELT": 22.91}, "NADEx": {"ICEWS14": 38.39, "ICEWS18": 28.21, "ICEWS05-15": 41.16}}
for nm, B in (("published", P), ("our reruns, seed means", R)):
    print(nm); tot = [0, 0]
    for b in B:
        x = [(m, d, a - B[b][d], s - B[b][d]) for (m, d), (a, s) in L.items() if d in B[b]]; f = sum(u > 0 > v for *_, u, v in x); tot[0] += f; tot[1] += len(x)
        print(f"  {b}: {f} of {len(x)} change sign |", "; ".join(f"{m} {d} {u:+.2f}/{v:+.2f}" for m, d, u, v in x))
    print("  total", tot)
