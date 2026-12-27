"""Results with three seeds, from the saved per-question ranks: gain from the question list, its share in the nine
relations, the gain on one-row data, TransFIR with the previous day's list beside RE-GCN, and LogCL without same-day
reverse facts.

    python setup_workspace.py                          once, for the relation names
    python experiments/three_seeds/three_seeds.py

MRR x100, time-aware filtered, ties counted half, both directions. 1/rank is averaged over the seeds for every question.
Intervals: 95%, 4,000 resamples of whole test days (GDELT: blocks of six hours), with the same draw on both data sets."""
import glob, os, sys
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
RAW = f"{ROOT}/work/nng/work/data/raw/data/"
NINE = ("Consult", "Engage in negotiation", "Sign formal agreement", "Discuss by telephone", "Meet at a 'third' location", "Make a visit",
        "Host a visit", "Provide military protection or peacekeeping", "Receive deployment of peacekeepers")
FILES = {}
for f in sorted(glob.glob(f"{ROOT}/results/**/*.npz", recursive=True), key=lambda p: "refix" in p):
    FILES[os.path.basename(f)[:-4].split("__")[-1]] = f                     # LogCL: the rescored files come last and win


def load(run):
    """Questions with the time step numbered from 0, and 100/rank."""
    z = np.load(FILES[run]); a, b = ("question", "ours") if "ours" in z.files else ("test_question", "test_rank")
    q = z[a].astype(np.int64); q[:, 3] = np.unique(q[:, 3], return_inverse=True)[1]
    return q, 100 / z[b].astype(float)


def seeds(run, want=(0, 1, 2)):
    have = [s for s in want if f"{run}_seed{s}" in FILES]; out = [load(f"{run}_seed{s}") for s in have]
    for q, _ in out: assert np.array_equal(q, out[0][0]), run
    return (out[0][0], np.array([x for _, x in out]), have) if out else (None, None, [])


def draws(t, *vals):
    """Resampled sums of each array of values over whole steps t."""
    n = t.max() + 1; I = np.random.default_rng(0).integers(0, n, (4000, n)); return [np.bincount(t, v, n)[I].sum(1) for v in vals]


def ci(v, d=2): return "[%.*f, %.*f]" % (d, np.percentile(v, 2.5), d, np.percentile(v, 97.5))


def nine_mask(q, folder):
    names = [l.rstrip("\n").split("\t")[0].replace("_", " ") for l in open(RAW + folder + "/relation2id.txt", encoding="utf-8")]
    return np.isin(q[:, 1] % len(names), [i for i, s in enumerate(names) if s in NINE])


DONE = {}


def gain(title, run, folder=None, share=False, block=1):
    q, x, have = seeds(run + "_released"); p, y, have2 = seeds(run + "_strict"); keep = [s for s in have if s in have2]
    if not keep: print(f"\n{title}: not in this copy"); return
    x, y = x[[have.index(s) for s in keep]], y[[have2.index(s) for s in keep]]; assert np.array_equal(q, p)
    t = q[:, 3] // block; one = np.ones(len(q)); d = (x - y).mean(0); print(f"\n{title}: {len(q)} questions, {len(keep)} seeds")
    m = nine_mask(q, folder) if folder else None
    for s, a, b in zip(keep, x, y):
        g, n = draws(t, a - b, one); part = f"  in the nine relations {100 * (a - b)[m].sum() / (a - b).sum():.0f}%" if share else ""
        print(f"  seed {s}  {a.mean():6.2f} {b.mean():6.2f}  {(a - b).mean():+.2f} {ci(g / n)}{part}")
    g, n = draws(t, d, one); sd = lambda v: f"{v.mean():.2f}" + (f"±{v.mean(1).std(ddof=1):.2f}" if len(v) > 1 else "")
    print(f"  mean    {sd(x)} {sd(y)}  {d.mean():+.2f} {ci(g / n)}")
    if folder:
        if share: i, a = draws(t, d * m, d); print(f"  share of the gain in the nine relations {100 * d[m].sum() / d.sum():.0f}% {ci(100 * i / a, 0)}")
        i, k = draws(t, d * m, 1. * m); o, l = draws(t, d * ~m, 1. * ~m); print(f"  gain inside the nine relations {d[m].mean():+.2f} {ci(i / k)}, outside {d[~m].mean():+.2f} {ci(o / l)}")
    DONE[run] = (q, d, (x - y).mean(1), keep)


def removed(title, a, b):
    if a not in DONE or b not in DONE: return
    (q, d, g, u), (p, e, h, v) = DONE[a], DONE[b]; A, n = draws(q[:, 3], d, np.ones(len(d))); B, m = draws(p[:, 3], e, np.ones(len(e)))
    one = ", ".join(f"{100 * (1 - h[v.index(s)] / g[u.index(s)]):.0f}%" for s in u if s in v)
    print(f"\n{title}: share of the gain that is gone on one-row data\n  own test sets {100 * (1 - e.mean() / d.mean()):.0f}% {ci(100 * (1 - (B / m) / (A / n)), 0)}; per seed {one}")
    key = {tuple(z): i for i, z in enumerate(q.tolist())}; j = np.array([k for k, z in enumerate(p.tolist()) if tuple(z) in key]); i = np.array([key[tuple(z)] for z in p[j].tolist()])
    A, B, n = draws(q[i, 3], d[i], e[j], np.ones(len(i))); print(f"  {len(i)} shared questions: {d[i].mean():+.2f} {ci(A / n)} before, {e[j].mean():+.2f} {ci(B / n)} after, {100 * (1 - e[j].sum() / d[i].sum()):.0f}% {ci(100 * (1 - B / A), 0)} gone")


def per_seed(title, a, b):
    """Shared questions, one line per seed: gain before and after, inside the nine relations, and the change on all other relations (after minus before)."""
    q, x, _ = seeds(a + "_released"); y = seeds(a + "_strict")[1]; p, u, _ = seeds(b + "_released"); v = seeds(b + "_strict")[1]
    if x is None or u is None: return
    key = {tuple(z): i for i, z in enumerate(q.tolist())}; j = np.array([k for k, z in enumerate(p.tolist()) if tuple(z) in key]); i = np.array([key[tuple(z)] for z in p[j].tolist()])
    t = q[i, 3]; one = np.ones(len(i)); m = nine_mask(q[i], "ICEWS14s"); print(f"\n{title}, {len(i)} shared questions, per seed: before, after, gone, nine relations, change on the others")
    for s in range(len(x)):
        d, e = (x - y)[s][i], (u - v)[s][j]; A, B, n = draws(t, d, e, one); C, k = draws(t, (e - d) * ~m, 1. * ~m)
        print(f"  seed {s}  {d.mean():+.2f} {ci(A / n)}  {e.mean():+.2f} {ci(B / n)}  {100 * (1 - e.sum() / d.sum()):.0f}% {ci(100 * (1 - B / A), 0)}  {d[m].mean():+.2f} to {e[m].mean():+.2f}  {(e - d)[~m].mean():+.2f} {ci(C / k)}")


def reverse_asked(q, relations):
    """True where the reverse of a question's fact (actors swapped, any relation) is also asked that day in the same direction."""
    inv = q[:, 1] >= relations; a, b = np.where(inv, q[:, 2], q[:, 0]), np.where(inv, q[:, 0], q[:, 2]); N, T = q[:, [0, 2]].max() + 1, q[:, 3].max() + 1
    code = lambda u, v: (u * N + v) * T + q[:, 3]
    return np.isin(code(b, a), code(a, b)) & (a != b)


def previous_day():
    q, y, have = seeds("transfir_own18_yesterday"); r = seeds("regcn_ICEWS18")[1]; a, b = seeds("transfir_own18_released")[1], seeds("transfir_own18_strict")[1]
    if not have: return
    m = np.load(FILES[f"transfir_own18_yesterday_seed{have[0]}"])["test_new"].astype(bool); t = q[m, 3]; one = np.ones(m.sum())
    V = {k: v[:, m] for k, v in (("the day's list", a), ("the previous day's list", y), ("no list", b), ("RE-GCN", r))}
    print(f"\nTransFIR on ICEWS18 in its authors' setting, {m.sum()} questions with a new entity")
    for k, v in V.items(): g, n = draws(t, v.mean(0), one); print(f"  {k:24s} {v.mean():.2f} {ci(g / n)}   seeds {', '.join('%.2f' % z for z in v.mean(1))}")
    for k in ("the day's list", "no list", "RE-GCN"):
        d = V["the previous day's list"].mean(0) - V[k].mean(0); g, n = draws(t, d, one); print(f"  previous day's list minus {k}: {d.mean():+.2f} {ci(g / n)}")


def reverses():
    S = {k: DONE.get(r) for k, r in (("one-row data", "logcl_one18"), ("without same-day reverses", "logcl_norev18"), ("control", "logcl_norev18ctrl"))}
    if None in S.values(): return
    K = {k: {tuple(z): i for i, z in enumerate(v[0].tolist())} for k, v in S.items()}; C = [z for z in K["one-row data"] if all(z in x for x in K.values())]
    t = np.array([z[3] for z in C]); one = np.ones(len(C)); G = {k: S[k][1][[K[k][z] for z in C]] for k in S}; print(f"\nLogCL, the {len(C)} questions that all three versions of one-row ICEWS18 share")
    for k, v in G.items(): g, n = draws(t, v, one); print(f"  gain, {k:28s} {v.mean():+.2f} {ci(g / n)}")
    q = S["one-row data"][0]; h = reverse_asked(q, 256); d = S["one-row data"][1]; A, B = draws(q[:, 3], d * h, d)
    print(f"  {100 * d[h].sum() / d.sum():.0f}% {ci(100 * A / B, 0)} of the gain on one-row data is on the {100 * h.mean():.1f}% of questions whose reverse is still asked")
    h = h[[K["one-row data"][z] for z in C]]
    for name, m in (("with a reverse", h), ("without one", ~h)):
        for k, v in G.items(): g, n = draws(t, v * m, 1. * m); print(f"  {m.sum()} {name}: gain, {k:28s} {v[m].mean():+.2f} {ci(g / n)}")
    for k in ("without same-day reverses", "control"): g, n = draws(t, G[k], G["one-row data"]); print(f"  share of the one-row gain gone, {k:26s} {100 * (1 - G[k].sum() / G['one-row data'].sum()):.0f}% {ci(100 * (1 - g / n), 0)}")
    d = G["control"] - G["without same-day reverses"]; g, n = draws(t, d, one); print(f"  control minus without same-day reverses {d.mean():+.2f} {ci(g / n)}")


print("                 with  without  gain")
for title, run, folder, share, block in (
        ("LogCL, ICEWS14", "logcl_orig", "ICEWS14s", True, 1), ("LogCL, ICEWS18", "logcl_i18", "ICEWS18", True, 1), ("Re-Temp, ICEWS14", "retemp_orig", "ICEWS14s", True, 1),
        ("Re-Temp, ICEWS18", "retemp_i18", "ICEWS18", True, 1), ("Re-Temp, ICEWS05-15", "retemp_i0515", "ICEWS05-15", True, 1), ("Re-Temp, GDELT", "retemp_gdelt", None, False, 24),
        ("DyHist, ICEWS14", "dyhist_orig", "ICEWS14s", True, 1), ("TransFIR, ICEWS14", "transfir_std", "ICEWS14s", True, 1), ("TransFIR, ICEWS18", "transfir_i18", "ICEWS18", True, 1),
        ("LogCL, one-row ICEWS14", "logcl_one", "ICEWS14s", False, 1), ("LogCL, one-row ICEWS18", "logcl_one18", "ICEWS18", False, 1), ("Re-Temp, one-row ICEWS14", "retemp_one", "ICEWS14s", False, 1),
        ("Re-Temp, one-row ICEWS18", "retemp_one18", "ICEWS18", False, 1), ("DyHist, one-row ICEWS14", "dyhist_one", "ICEWS14s", False, 1), ("TransFIR, one-row ICEWS14", "transfir_one", "ICEWS14s", False, 1),
        ("TransFIR, one-row ICEWS18", "transfir_one18", "ICEWS18", False, 1), ("LogCL, one-row ICEWS18 without same-day reverses", "logcl_norev18", "ICEWS18", False, 1),
        ("LogCL, one-row ICEWS18, control", "logcl_norev18ctrl", "ICEWS18", False, 1)): gain(title, run, folder, share, block)
for title, a, b in (("LogCL, ICEWS14", "logcl_orig", "logcl_one"), ("LogCL, ICEWS18", "logcl_i18", "logcl_one18"), ("Re-Temp, ICEWS14", "retemp_orig", "retemp_one"), ("Re-Temp, ICEWS18", "retemp_i18", "retemp_one18"),
                    ("DyHist, ICEWS14", "dyhist_orig", "dyhist_one"), ("TransFIR, ICEWS14", "transfir_std", "transfir_one"), ("TransFIR, ICEWS18", "transfir_i18", "transfir_one18")): removed(title, a, b)
for title, m in (("LogCL", "logcl"), ("Re-Temp", "retemp"), ("DyHist", "dyhist")): per_seed(f"{title}, ICEWS14", m + "_orig", m + "_one")
previous_day(); reverses()
