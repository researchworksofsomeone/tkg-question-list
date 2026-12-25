# Name-quotient cells for never-seen pairs: an entity name "Role_(Country)" or "Country" gives two quotients,
# country(e) and role(e). Cell (country-relation): did entities of s's country do rh to entities like o (same role/country)?
import sys, re, json, numpy as np
exec(open("unseen.py").read().split("R = {k")[0])
inv = {v: k for k, v in E.items()}
def parse(n):
    m = re.match(r"^(.*)_\((.*)\)$", n)
    return (m.group(2), m.group(1)) if m else (n, "<country>")
cty = np.array([hash(parse(inv[i])[0]) % (1 << 40) for i in range(NE)]); role = np.array([hash(parse(inv[i])[1]) % (1 << 40) for i in range(NE)])
cid = {c: i for i, c in enumerate(np.unique(cty))}; rid = {c: i for i, c in enumerate(np.unique(role))}
cty = np.array([cid[c] for c in cty]); role = np.array([rid[c] for c in role]); NC, NRo = len(cid), len(rid)
print("countries", NC, "roles", NRo)
R = {k: [] for k in ("hop2", "same_cty", "abstract_cell", "abstract*hop2", "all")}
from collections import Counter, defaultdict
for s, rh, o, t in te:
    h = hist(s, t)
    if len(h) and (h[:, 2] == o).any(): continue
    seen = np.zeros(NE, bool); seen[h[:, 2]] = True; seen[s] = True
    hp = np.zeros(NE)
    for x in np.unique(h[-30:, 2]):
        g = hist(x, t)[-30:]; np.add.at(hp, g[:, 2], 1.0)
    sc_c = (cty == cty[s]).astype(float)
    # abstract cell: past facts (s', rh, o') with role(s')=role(s) or cty(s')=cty(s), lifted to (cty(o'), role(o')) classes
    past = allf[(allf[:, 3] < t) & (allf[:, 1] == rh) & (cty[allf[:, 0]] == cty[s])]
    cls = Counter(zip(cty[past[:, 2]], role[past[:, 2]]))
    key = cty * NRo + role; tabc = np.zeros(NC * NRo)
    for (a, b), v in cls.items(): tabc[a * NRo + b] = v
    ab = tabc[key]
    pr = np.zeros(NE); np.add.at(pr, past[:, 2], 1.0)
    R["hop2"].append(rank(hp, s, rh, o, t, seen)); R["same_cty"].append(rank(sc_c + 1e-3 * hp, s, rh, o, t, seen))
    R["abstract_cell"].append(rank(ab, s, rh, o, t, seen)); R["abstract*hop2"].append(rank((ab + 1) * (hp + 0.5), s, rh, o, t, seen))
    R["all"].append(rank((ab + 1) * (hp + 0.5) * (1 + sc_c), s, rh, o, t, seen))
print({k: round(float(np.mean(v)), 4) for k, v in R.items()}, "n=", len(R["all"]))
