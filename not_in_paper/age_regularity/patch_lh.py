"""Patches for the long-history experiment, applied to the closure-seeds notebook text (each must match once)."""
LOADER = '''

# ------------------------------------------------------------------------------------------------- long history
LONG_HISTORY = {
    # name: (base dataset, extension dataset, first base day in extension days, extension day of base raw time 0)
    # ICEWS14 day t (raw 1..365) == ICEWS05-15 day t + 3286: verified on 20,000 mappable facts (100% match at this
    # offset, 13% at +-1 day). Only extension facts with day < 3287 (strictly before 2014-01-01) are used.
    "ICEWS14-LH": ("ICEWS14", "ICEWS05-15", 3287, 3286),
}


def _norm_names(path):
    d = {}
    with open(path, encoding="utf-8") as fh:
        for l in fh:
            p = l.rstrip("\\n").split("\\t")
            if len(p) >= 2:
                d[int(p[1])] = p[0].replace("_", " ").strip('"')
    return d


def load_long_history(raw, name):
    """The base benchmark with real earlier history prepended: extension facts strictly before the base's first day,
    mapped to the base's ids by normalised entity and relation names (unmapped facts dropped). Validation and test
    questions, ids and names are the base's, unchanged. D['t0_fixed'] is the time index of the base run's T0, so the
    arbiter learns from exactly the same days as in the base run; only the history the cells read is longer."""
    base, ext, first_day, off = LONG_HISTORY[name]
    B = load_dataset(raw, base)
    db, de = os.path.join(raw, DATASETS[base][1]), os.path.join(raw, DATASETS[ext][1])
    eb, ee = _norm_names(os.path.join(db, "entity2id.txt")), _norm_names(os.path.join(de, "entity2id.txt"))
    rb, re_ = _norm_names(os.path.join(db, "relation2id.txt")), _norm_names(os.path.join(de, "relation2id.txt"))
    ieb, irb = {v: k for k, v in eb.items()}, {v: k for k, v in rb.items()}
    if len(ieb) != len(eb) or len(irb) != len(rb):
        raise RuntimeError(f"{base}: normalised names are not unique; the name join is not safe")
    me = {k: ieb[v] for k, v in ee.items() if v in ieb}
    mr = {k: irb[v] for k, v in re_.items() if v in irb}

    def raw_rows(d, f):
        with open(os.path.join(d, f)) as fh:
            return np.array([[int(x) for x in l.split()[:4]] for l in fh if l.strip()], np.int64)
    braw = {k: raw_rows(db, f"{k}.txt") for k in ("train", "valid", "test")}
    old = []
    for k in ("train", "valid", "test"):
        for s, r, o, t in raw_rows(de, f"{k}.txt"):
            if t < first_day and s in me and o in me and r in mr:
                old.append((me[s], mr[r], me[o], t - off))
    old = np.array(old, np.int64).reshape(-1, 4)
    if len(old) and old[:, 3].max() >= braw["train"][:, 3].min():
        raise RuntimeError("long history: an extension fact is not strictly before the base's first day")
    allraw = np.unique(np.concatenate([old[:, 3]] + [v[:, 3] for v in braw.values()]))
    tix = {int(t): i for i, t in enumerate(allraw)}
    enc = {"train": np.vstack([old, braw["train"]]), "valid": braw["valid"].copy(), "test": braw["test"].copy()}
    for k in enc:
        enc[k][:, 3] = np.array([tix[int(t)] for t in enc[k][:, 3]])
    base_allt = np.unique(np.concatenate([v[:, 3] for v in braw.values()]))
    btr = np.array([np.searchsorted(base_allt, t) for t in braw["train"][:, 3]])
    t0_base_raw = int(base_allt[int(np.quantile(btr, 0.4))])        # the base run's T0 (ranker_train_quantile 0.4)
    D = dict(name=name, splits=enc, names=B["names"], NE=B["NE"], NR=B["NR"], NT=len(allraw), t0_fixed=tix[t0_base_raw],
             long_history=dict(base=base, extension=ext, facts_added=int(len(old)), entities_mapped=len(me),
                               relations_mapped=len(mr), first_base_index=tix[int(base_allt[0])]))
    for k in ("valid", "test"):    # the questions themselves are unchanged
        assert np.array_equal(enc[k][:, :3], B["splits"][k][:, :3])
    return D
'''
P = [
    # 1. the loader after with_inverse
    ("def with_inverse(a, NR):", LOADER.lstrip("\n") + "\n\ndef with_inverse(a, NR):"),
    # 2. load_dataset dispatches long-history names
    ("def load_dataset(raw, name):\n    src, folder, fmt = DATASETS[name]",
     "def load_dataset(raw, name):\n    if name in globals().get(\"LONG_HISTORY\", {}):\n        return load_long_history(raw, name)\n    src, folder, fmt = DATASETS[name]"),
    # 3. T0 fixed to the base run's day for long-history datasets
    ("    T0 = int(np.quantile(M.tr[:, 3], cfg[\"ranker_train_quantile\"]))   # neural cell sees only facts before T0",
     "    T0 = int(D[\"t0_fixed\"]) if \"t0_fixed\" in D else int(np.quantile(M.tr[:, 3], cfg[\"ranker_train_quantile\"]))   # neural cell sees only facts before T0"),
]


def apply(text):
    for a, b in P:
        n = text.count(a)
        assert n == 1, (n, a[:70])
        text = text.replace(a, b)
    return text
