"""Rebuilds the main table of the paper (MRR with and without the day's question list) from the saved per-question ranks.

    python setup_workspace.py       once, for the relation names
    python summarize_results.py

released: with the list, strict: retrained without it. MRR x100, time-aware filtered, ties counted half, both directions.
Gain: released minus strict with a 95% interval from 2,000 resamples of whole test steps. Nine: share of the gain on
questions whose relation is one of the nine that ICEWS stores as two mirrored rows."""
import glob, os
import numpy as np

RAW = "work/nng/work/data/raw/data/"
NINE = {"Consult", "Engage in negotiation", "Sign formal agreement", "Discuss by telephone", "Meet at a 'third' location", "Make a visit",
        "Host a visit", "Provide military protection or peacekeeping", "Receive deployment of peacekeepers"}
DATA = {"orig": "ICEWS14", "cl": "ICEWS14, contrastive loss", "i18": "ICEWS18", "i0515": "ICEWS05-15", "gdelt": "GDELT", "wiki": "WIKI",
        "one": "ICEWS14, one row", "one18": "ICEWS18, one row", "norev18": "ICEWS18, one row, no reverses", "norev18ctrl": "ICEWS18, one row, control",
        "std": "ICEWS14", "own": "ICEWS14, TransFIR's split", "own18": "ICEWS18, TransFIR's split"}
FOLDER = {"orig": "ICEWS14s", "cl": "ICEWS14s", "one": "ICEWS14s", "std": "ICEWS14s", "own": "ICEWS14s", "i0515": "ICEWS05-15"}


def ranks(path):
    z = np.load(path)
    return (z["question"], z["ours"]) if "ours" in z.files else (z["test_question"], z["test_rank"])


def runs():
    out = {}
    for f in glob.glob("results/list_*/**/*.npz", recursive=True):
        name = os.path.basename(f)[:-4].split("__")[-1]                       # model_data_arm_seedK
        if "refix" in f and name in out: continue
        if "refix" not in f or name not in out: out[name] = f
    return out


R = runs(); rows = []
for name, f in R.items():
    model, ds, arm, seed = name.split("_")
    if arm != "released" or name.replace("released", "strict") not in R: continue
    q, a = ranks(f); p, b = ranks(R[name.replace("released", "strict")]); assert np.array_equal(q, p), name
    x, y = 100 / a.astype(float), 100 / b.astype(float); d = x - y
    t = np.unique(q[:, 3], return_inverse=True)[1]; n = t.max() + 1; I = np.random.default_rng(0).integers(0, n, (2000, n))
    boot = np.bincount(t, d, n)[I].sum(1) / np.bincount(t, minlength=n)[I].sum(1)
    share = ""
    if ds not in ("gdelt", "wiki"):
        names = [l.rstrip("\n").split("\t")[0].replace("_", " ") for l in open(f"{RAW}{FOLDER.get(ds, 'ICEWS18')}/relation2id.txt")]
        nine = np.isin(q[:, 1] % len(names), [i for i, s in enumerate(names) if s in NINE])
        if d.mean() > 2: share = f"{100 * d[nine].sum() / d.sum():.0f}%"
    rows.append((list(DATA).index(ds), model, seed, DATA[ds], x.mean(), y.mean(), d.mean(), *np.percentile(boot, [2.5, 97.5]), share))
print(f"{'data':32s}{'model':9s}{'seed':6s}{'released':>9s}{'strict':>8s}{'gain':>8s}  95% interval        nine")
for _, m, s, ds, x, y, d, lo, hi, share in sorted(rows):
    print(f"{ds:32s}{m:9s}{s[4:]:6s}{x:9.2f}{y:8.2f}{d:+8.2f}  [{lo:.2f}, {hi:.2f}]".ljust(88) + share)
