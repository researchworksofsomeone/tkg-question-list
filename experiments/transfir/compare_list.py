"""TransFIR with and without the day's question list, from the saved per-question ranks.

    python setup_workspace.py                         once, for the relation names
    python experiments/transfir/compare_list.py

Runs: transfir_<setting>_<variant>_seed<k>.npz in results/list_controls/transfir/ and .../seeds/. Variants: released (the day's list), strict (no list),
yesterday (the previous day's list). Settings: std, i18 = standard split of ICEWS14 and ICEWS18 with the time-aware filter; one, one18 = the same
with one row per event; own, own18 = the authors' split, no filter, scored on new entities (a question counts if its subject or answer appears on
no earlier day). MRR x100, ties counted half. Intervals: 4,000 resamples of whole test days."""
import os
import numpy as np

D, RAW = ("results/list_controls/transfir/", "results/list_controls/seeds/"), "work/nng/work/data/raw/data/"
NINE = {"Consult", "Engage in negotiation", "Sign formal agreement", "Discuss by telephone", "Meet at a 'third' location", "Make a visit",
        "Host a visit", "Provide military protection or peacekeeping", "Receive deployment of peacekeepers"}
PUBLISHED = {"own": (16.87, 11.75), "own18": (11.77, 9.47)}   # new entities: TransFIR and RE-GCN, from the TransFIR paper


def load(setting, arm, seed=0):
    f = [p for d in D if os.path.exists(p := f"{d}transfir_{setting}_{arm}_seed{seed}.npz")]
    if not f: return None
    z = np.load(f[0]); return z["test_question"], 100 / z["test_rank"].astype(float), z["test_new"].astype(bool)


def nine(setting, q):
    names = [l.rstrip("\n").split("\t")[0].replace("_", " ") for l in open(f"{RAW}{'ICEWS18' if setting.endswith('18') else 'ICEWS14s'}/relation2id.txt", encoding="utf-8")]
    return np.isin(q[:, 1] % len(names), [i for i, s in enumerate(names) if s in NINE])


def ci(v): return "[%.2f, %.2f]" % tuple(np.percentile(v, [2.5, 97.5]))


def compare(setting, x, y, q, m, label):
    """Prints one line: the mean with the list, the mean without it, the gain, its interval and its share inside the nine relations."""
    k, d = nine(setting, q), x - y; t = np.unique(q[:, 3], return_inverse=True)[1]; T = t.max() + 1; I = np.random.default_rng(0).integers(0, T, (4000, T))
    S = lambda w: np.bincount(t[w], d[w], T)[I].sum(1); N = np.bincount(t[m], minlength=T)[I].sum(1)
    inside = f"; inside the nine relations {100 * d[m & k].sum() / d[m].sum():.0f}% {ci(100 * S(m & k) / S(m))}" if d[m].mean() > 2 else ""
    print(f"{setting:6s}{label:38s}{x[m].mean():6.2f}{y[m].mean():7.2f}   gain {d[m].mean():+.2f} {ci(S(m) / N)}{inside}")


GAIN = {}
for setting in ("std", "one", "i18", "one18", "own", "own18"):
    A = {arm: {s: r for s in range(3) if (r := load(setting, arm, s))} for arm in ("released", "strict", "yesterday")}
    if not A["released"]: print(f"{setting}: not in this release"); continue
    first = A["released"][min(A["released"])]; q = first[0]; m = first[2] if setting in PUBLISHED else np.ones(len(q), bool); print()
    for v in A.values():
        for r in v.values(): assert np.array_equal(q, r[0])
    for arm, name in (("strict", "no list"), ("yesterday", "previous day's")):
        both = [s for s in A[arm] if s in A["released"]]
        for s in both: compare(setting, A["released"][s][1], A[arm][s][1], q, m, f"seed {s}, list / {name}")
        if len(both) > 1: compare(setting, np.mean([A["released"][s][1] for s in both], 0), np.mean([A[arm][s][1] for s in both], 0), q, m, f"mean of {len(both)} seeds, list / {name}")
        if arm == "strict": GAIN[setting] = q, np.mean([A["released"][s][1] - A[arm][s][1] for s in both], 0), len(both)
    if setting in PUBLISHED:
        print(f"      published for new entities: TransFIR {PUBLISHED[setting][0]}, RE-GCN {PUBLISHED[setting][1]}")
        compare(setting, np.mean([r[1] for r in A["released"].values()], 0), np.mean([r[1] for r in A["strict"].values()], 0), q, m | True, "all questions, list / no list")
print()
for a, b, name in (("std", "one", "ICEWS14"), ("i18", "one18", "ICEWS18")):
    if a not in GAIN or b not in GAIN: continue
    (q, d, n), (p, e, k) = GAIN[a], GAIN[b]; K = {tuple(x): i for i, x in enumerate(q.tolist())}; i, j = np.array([(K[tuple(x)], h) for h, x in enumerate(p.tolist()) if tuple(x) in K]).T
    print(f"{name}, original data ({n} seeds) and one row per event ({k} seeds): on their own test sets the gain is {d.mean():.2f} and {e.mean():.2f}, {100 * (1 - e.mean() / d.mean()):.0f}% gone; "
          f"on the {len(i)} shared questions {d[i].mean():.2f} and {e[j].mean():.2f}, {100 * (1 - e[j].mean() / d[i].mean()):.0f}% gone")
