# ------------------------------------------------------------------------------------------------- one-row ICEWS18 without same-day reverses
NOREV, NOREV_CTRL = "YAGO", "WIKI"   # two folder names their loader accepts and their release does not ship; both hold one-row ICEWS18 with rows deleted


def make_norev_18(repo, log):
    """From one-row ICEWS18 (same-day row (s, r, o) has a reverse if any row (o, r', s) exists that day):
    NOREV:      of every pair of actors with rows in both directions on a day, one direction is kept, chosen at random; the rows
                of the other direction are deleted. No question's answer is then asked about by a row of the same two actors.
    NOREV_CTRL: per day, as many rows are deleted at random from the rows without a reverse; every reverse stays.
    The filters still hold every true fact of the day, including deleted rows."""
    src = os.path.join(repo, "data", ONE_COPY_18); rng = np.random.default_rng(228); sizes = {}
    for d in (NOREV, NOREV_CTRL):
        os.makedirs(os.path.join(repo, "data", d), exist_ok=True)
        for f in ("stat.txt", "entity2id.txt", "relation2id.txt", "e-w-graph.txt", "valid_filter.txt", "test_filter.txt"):
            shutil.copyfile(os.path.join(src, f), os.path.join(repo, "data", d, f))
    for n in ("train", "valid", "test"):
        b = np.loadtxt(os.path.join(src, n + ".txt"), dtype=np.int64)[:, :4]; E, days = b[:, [0, 2]].max() + 1, b[:, 3]
        up = b[:, 0] < b[:, 2]; code = lambda s, o: (days * E + s) * E + o
        rev = np.isin(code(b[:, 0], b[:, 2]), code(b[:, 2], b[:, 0])) & (b[:, 0] != b[:, 2])
        pair = code(np.minimum(b[:, 0], b[:, 2]), np.maximum(b[:, 0], b[:, 2]))
        u, inv = np.unique(pair, return_inverse=True); keep_up = (rng.random(len(u)) < .5)[inv]
        drop = rev & (up != keep_up); cut = np.zeros(len(b), bool)
        for d in np.unique(days):
            c, k = np.flatnonzero((days == d) & ~rev), int((drop & (days == d)).sum())
            if k > len(c):
                raise RuntimeError(f"control: day {d} has only {len(c)} rows without a reverse, {k} needed")
            cut[rng.choice(c, k, replace=False)] = True
        for d, x in ((NOREV, b[~drop]), (NOREV_CTRL, b[~cut])):
            if len(np.unique(x[:, 3])) != len(np.unique(days)):
                raise RuntimeError(f"{d}: a {n} day has no rows left")
            k2 = (x[:, 3] * E + x[:, 0]) * E + x[:, 2]; r2 = np.isin(k2, (x[:, 3] * E + x[:, 2]) * E + x[:, 0]) & (x[:, 0] != x[:, 2])
            if (d == NOREV and r2.any()) or (d == NOREV_CTRL and r2.sum() != rev.sum()):
                raise RuntimeError(f"{d}: wrong number of same-day reverses in {n}")
            np.savetxt(os.path.join(repo, "data", d, n + ".txt"), x, fmt="%d", delimiter="\t")
        sizes[n] = dict(before=len(b), reverse=int(rev.sum()), after=int((~drop).sum()), control=int((~cut).sum()))
    log(f"    one-row ICEWS18 without same-day reverses, and its control: {sizes}")
