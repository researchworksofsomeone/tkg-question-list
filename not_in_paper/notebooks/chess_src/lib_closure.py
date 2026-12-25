# ======================================================================================================
# THE CLOSURE LEARNER (the method of the paper). A neurosymbolic world model that predicts the next state by
# deriving it from witnessed transitions, and hands to the neural model only what it cannot derive.
#   1. memory      : the exact pattern (G1) was witnessed -> its most frequent outcome
#   2. symmetry    : a board map g whose (map, piece) cell survived every orbit collision in training, and g(x) was
#                    witnessed -> the mapped outcome of g(x)
#   3. rule cells  : the finest coarser cell (G2 displacement, then G3 direction) that no training example contradicts
#                    (one disagreeing sub-pattern kills a cell for good)
#   4. composition : the move is a chain of witnessed moves on one line, and the composition cell of this piece was
#                    never contradicted in training (it is tested on every training move that is itself derivable)
#   5. neural      : everything else goes to the trained transformer world model
# Outcomes are explicit: the set of changed squares in the mover's frame (the from-square as its own token, the others
# relative to the target square) plus the change of the extra tokens. Castling rights are a separate factor with three
# values per right: kept, cleared, or "no evidence" (the right was already gone, so the example can neither confirm nor
# contradict a rule about it). Evidence that cannot falsify does not count, which is the falsification principle. So a predicted outcome is applied to the test
# position, and the prediction is right only if the whole next state is right.
# ======================================================================================================
_PERM_META = np.r_[0, 3, 4, 1, 2, 5, np.arange(11, 16), np.arange(6, 11), 17, 16]   # black <-> white extra tokens
_FROM_TOK = 0
_T_OUT = np.random.default_rng(4242).integers(1, 2 ** 62, (17 * 17 + 1, 16), dtype=np.int64).astype(np.uint64)
_T_META = np.random.default_rng(4343).integers(1, 2 ** 62, (18, 16), dtype=np.int64).astype(np.uint64)


def norm_states(S, S2):
    """Both states in the mover's frame (side to move = White, board seen from its side)."""
    S = np.asarray(S).astype(np.int16)
    S2 = np.asarray(S2).astype(np.int16)
    black = S[:, 64] != 1
    out = []
    for X in (S, S2):
        Y = X.copy()
        b = Y[black]
        sq = b[:, :64][:, np.arange(64) ^ 56]
        sq = np.where(sq == 0, 0, np.where(sq <= 6, sq + 6, sq - 6))
        meta = b[:, 64:][:, _PERM_META]
        meta[:, 0] = 1 - meta[:, 0]
        Y[black] = np.hstack([sq, meta])
        out.append(Y)
    return out[0], out[1], black


def _rel_tok(sq, ts):
    return (sq // 8 - ts // 8 + 8) * 17 + (sq % 8 - ts % 8 + 8) + 1


def outcome_of(Sn, S2n, fsn, tsn):
    """Explicit outcome classes (uint64 hashes) of items already in the mover's frame."""
    n = len(Sn)
    diff = Sn[:, :64] != S2n[:, :64]
    rows, cols = np.nonzero(diff)
    tok = np.where(cols == fsn[rows], _FROM_TOK, _rel_tok(cols, tsn[rows]))
    h = np.zeros(n, np.uint64)
    np.add.at(h, rows, _T_OUT[tok, S2n[rows, cols]])
    dm = (S2n[:, 64:] - Sn[:, 64:]) % 16
    dm[:, 5] = S2n[:, 69]
    dm[:, 1:5] = 0                       # castling rights: separate factor (castle_actions)
    mh = np.zeros(n, np.uint64)
    for k in range(18):
        mh += _T_META[k, dm[:, k]]
    return h ^ (mh * np.uint64(0x9E3779B97F4A7C15)), dm


def castle_actions(Sn, S2n):
    """Per item and right (mover's frame: own king side, own queen side, opponent king side, opponent queen side):
    0 = no evidence (right already gone), 1 = kept, 2 = cleared."""
    b, a = Sn[:, 65:69] > 0, S2n[:, 65:69] > 0
    return np.where(~b, 0, np.where(a, 1, 2)).astype(np.int8)


def _merge_actions(acts):
    """Majority of the informative actions per right (0 if none); conflict = both 1 and 2 seen."""
    acts = np.asarray(acts).reshape(-1, 4)
    keep, clr = (acts == 1).sum(0), (acts == 2).sum(0)
    return tuple(int(x) for x in np.where(clr > keep, 2, np.where(keep > 0, 1, 0))), bool(((keep > 0) & (clr > 0)).any())


def explicit_outcome(Sn_row, S2n_row, fsn, tsn):
    """One item's outcome as Python data: (sorted ((token, code), ...), meta-change tuple)."""
    ch = np.flatnonzero(Sn_row[:64] != S2n_row[:64])
    toks = tuple(sorted((_FROM_TOK if c == fsn else int(_rel_tok(c, tsn)), int(S2n_row[c])) for c in ch))
    dm = ((S2n_row[64:].astype(int) - Sn_row[64:].astype(int)) % 16)
    dm[5] = int(S2n_row[69])
    dm[1:5] = 0
    return toks, tuple(int(x) for x in dm)


def hash_outcome(o):
    toks, dm = o
    h = 0
    for t, c in toks:
        h = (h + int(_T_OUT[t, c])) % (1 << 64)
    mh = 0
    for k, v in enumerate(dm):
        mh = (mh + int(_T_META[k, v])) % (1 << 64)
    return h ^ ((mh * 0x9E3779B97F4A7C15) % (1 << 64))


def apply_outcome(Sn_row, fsn, tsn, o, cact=(0, 0, 0, 0)):
    """Predicted next state (mover's frame) of one position under an explicit outcome and castling actions;
    None if it leaves the board."""
    toks, dm = o
    X = Sn_row.copy()
    for t, c in toks:
        if t == _FROM_TOK:
            if fsn == 64:
                return None
            sq = fsn
        else:
            dr, df = (t - 1) // 17 - 8, (t - 1) % 17 - 8
            r, f = tsn // 8 + dr, tsn % 8 + df
            if not (0 <= r < 8 and 0 <= f < 8):
                return None
            sq = r * 8 + f
        X[sq] = c
    meta = (X[64:].astype(int) + np.array(dm)) % 16
    meta[5] = dm[5]
    for k in range(4):
        if cact[k] == 2:
            meta[1 + k] = 0
    X[64:] = meta
    return X


def map_actions(cact, name):
    c = list(cact)
    if name == "file_mirror":
        c = [c[1], c[0], c[3], c[2]]
    return tuple(c)


def map_outcome(o, name):
    """The outcome of the mirrored move, as the map predicts it (file mirror also swaps the two castling sides and
    mirrors the en-passant file)."""
    toks, dm = o
    out = []
    for t, c in toks:
        if t == _FROM_TOK:
            out.append((t, c))
            continue
        dr, df = (t - 1) // 17 - 8, (t - 1) % 17 - 8
        if name == "file_mirror":
            df = -df
        elif name == "rank_mirror":
            dr = -dr
        elif name == "transpose":
            dr, df = df, dr
        out.append(((dr + 8) * 17 + (df + 8) + 1, c))
    dm = list(dm)
    if name == "file_mirror":
        dm[5] = 9 - dm[5] if dm[5] else 0
    return tuple(sorted(out)), tuple(dm)


CL_MAPS = ("file_mirror", "rank_mirror", "transpose")


def _coarse_keys(F):
    fs = np.where(F["fs"] == 64, F["ts"], F["fs"])
    dx, dy = F["ts"] % 8 - fs % 8, F["ts"] // 8 - fs // 8
    g = np.maximum(np.abs(dx), np.abs(dy))
    ux, uy = np.where(g > 0, dx // np.maximum(g, 1), 0), np.where(g > 0, dy // np.maximum(g, 1), 0)
    drop = (F["fs"] == 64).astype(np.int64)
    flags = ((F["promo"] * 2 + F["cap"]) * 2 + F["ep"]) * 2 + F["cas"]
    k2 = (((F["pt"] * 2 + drop) * 32 + dx + 16) * 32 + dy + 16) * 64 + flags
    k3 = (((F["pt"] * 2 + drop) * 4 + ux + 1) * 4 + uy + 1) * 64 + ((np.minimum(F["promo"], 1) * 2 + F["cap"]) * 2 + F["ep"]) * 2 + F["cas"]
    k3 = np.where(drop == 1, k2, k3)   # a drop's "direction" is its square; keep it at the G2 key
    return k2.astype(np.int64), k3.astype(np.int64)


class ClosureLearner:
    """Fit on training items (chunked arrays S, S2, A), predict exact next states of test items."""

    def __init__(self, min_collisions=3, comp_check=4000, seed=0):
        self.min_coll, self.comp_check, self.seed = min_collisions, comp_check, seed

    def _features(self, S, S2, A):
        F, key = chess_raw_keys(S, A)
        Sn, S2n, _ = norm_states(S, S2)
        h, _ = outcome_of(Sn, S2n, F["fs"], F["ts"])
        k2, k3 = _coarse_keys(F)
        return F, key, Sn, S2n, h, castle_actions(Sn, S2n), k2, k3

    def fit(self, chunks):
        keys, cls, k2s, k3s, acts, reps, comp_pool = [], [], [], [], [], {}, []
        rng = np.random.default_rng(self.seed)
        for S, S2, A in chunks:
            F, key, Sn, S2n, h, ca, k2, k3 = self._features(S, S2, A)
            keys.append(key); cls.append(h); k2s.append(k2); k3s.append(k3); acts.append(ca)
            u, first = np.unique(h, return_index=True)
            for hv, i in zip(u.tolist(), first.tolist()):
                if hv not in reps:
                    reps[hv] = explicit_outcome(Sn[i], S2n[i], int(F["fs"][i]), int(F["ts"][i]))
            take = rng.random(len(key)) < min(1.0, self.comp_check / max(len(key), 1) * 4)
            comp_pool.append((Sn[take], S2n[take], {k: v[take] for k, v in F.items()}, key[take]))
        key, cls, k2, k3, act = (np.concatenate(x) for x in (keys, cls, k2s, k3s, acts))
        self.reps = reps
        self.mem = self._table(key, None, cls, act, strict=False)          # 1. memory (modal outcome)
        self.cell2 = self._table(k2, key, cls, act, strict=True)           # 3. rule cells, falsifiable
        self.cell3 = self._table(k3, k2, cls, act, strict=True)
        self.count_cells = [self._table(k2, None, cls, act, strict=False), self._table(k3, None, cls, act, strict=False)]
        # 2. symmetry cells (map, piece): alive iff >= min collisions and every collision agrees
        self.sym_alive, self.sym_stats = {}, {}
        mk = np.array(sorted(self.mem), np.int64)
        Fk = _decode(mk)
        for name in CL_MAPS:
            gk = map_keys(Fk, name)
            for p_ in np.unique(Fk["pt"]).tolist():
                n_c = agree = 0
                for x, g in zip(mk[Fk["pt"] == p_].tolist(), gk[Fk["pt"] == p_].tolist()):
                    if g == x or g not in self.mem:
                        continue
                    n_c += 1
                    cx, ax = self.mem[x][:2]
                    cg, ag = self.mem[g][:2]
                    ok = hash_outcome(map_outcome(self.reps[cx], name)) == cg
                    ok = ok and all(a == 0 or b_ == 0 or a == b_ for a, b_ in zip(map_actions(ax, name), ag))
                    agree += int(ok)
                self.sym_stats[(name, int(p_))] = dict(collisions=n_c, agree=agree)
                self.sym_alive[(name, int(p_))] = n_c >= self.min_coll and agree == n_c
        # 4. composition cells per piece, tested on training moves derivable from OTHER witnessed moves
        self.edges = {}
        for k_, v in self.mem.items():
            d = _decode(np.array([k_]))
            if int(d["cas"][0]) or int(d["fs"][0]) == 64 or int(d["promo"][0]):
                continue
            self.edges.setdefault((int(d["pt"][0]), int(d["fs"][0]), int(d["ts"][0]), int(d["cap"][0])), v)
        self.comp_alive, self.comp_stats, tested = {}, {}, {}
        for Sn, S2n, F, key in comp_pool:
            for j in range(len(key)):
                p_ = int(F["pt"][j])
                if tested.get(p_, 0) >= self.comp_check:
                    continue
                pred = self._compose(Sn[j], F, j, exclude_direct=True)
                if pred is None:
                    continue
                tested[p_] = tested.get(p_, 0) + 1
                st = self.comp_stats.setdefault(p_, dict(tested=0, right=0))
                st["tested"] += 1
                st["right"] += int(np.array_equal(pred, S2n[j]))
        for p_, st in self.comp_stats.items():
            self.comp_alive[p_] = st["tested"] >= self.min_coll and st["right"] == st["tested"]
        return self

    @staticmethod
    def _table(cell, sub, cls, act, strict):
        """cell -> (outcome class, castling actions, distinct sub-patterns). strict: keep only cells whose distinct
        sub-patterns all share one outcome and never conflict on a castling right (one counterexample kills)."""
        cell = cell.astype(np.int64)
        o = np.lexsort((cls, cell))
        c_s, h_s, a_s = cell[o], cls[o], act[o]
        uc, start = np.unique(c_s, return_index=True)
        ends = np.r_[start[1:], len(c_s)]
        n_sub = {}
        if sub is not None:
            pr = np.unique(np.stack([cell, sub.astype(np.int64)], 1), axis=0)
            u2, cnt2 = np.unique(pr[:, 0], return_counts=True)
            n_sub = dict(zip(u2.tolist(), cnt2.tolist()))
        out = {}
        for k_, s0, e0 in zip(uc.tolist(), start.tolist(), ends.tolist()):
            hs = h_s[s0:e0]
            u, cn = np.unique(hs, return_counts=True)
            if strict and len(u) > 1:
                continue
            ca, conflict = _merge_actions(a_s[s0:e0])
            if strict and conflict:
                continue
            out[k_] = (int(u[np.argmax(cn)]), ca, n_sub.get(k_, 1))
        return out

    def _compose(self, Sn_row, F, j, exclude_direct=False):
        """Derive the move as a chain of witnessed moves of the same piece on one line, applied with a pass in between
        (so the side to move is the same for every step). Shortest chain; intermediate steps must be non-captures."""
        fs, ts, p_, cap = int(F["fs"][j]), int(F["ts"][j]), int(F["pt"][j]), int(F["cap"][j])
        if fs == 64 or int(F["cas"][j]) or int(F["promo"][j]):
            return None
        dx, dy = ts % 8 - fs % 8, ts // 8 - fs // 8
        k = max(abs(dx), abs(dy))
        if k < 2 or not (dx == 0 or dy == 0 or abs(dx) == abs(dy)):
            return None
        ux, uy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
        ray = [fs + i * (uy * 8 + ux) for i in range(k + 1)]
        prev = [None] * (k + 1)
        dist = [0] + [99] * k
        for b in range(1, k + 1):
            for a in range(b):
                if exclude_direct and a == 0 and b == k:
                    continue
                e = self.edges.get((p_, ray[a], ray[b], cap if b == k else 0))
                if e is not None and dist[a] + 1 < dist[b]:
                    dist[b], prev[b] = dist[a] + 1, a
        if dist[k] >= 99 or dist[k] < 2:
            return None
        hops, b = [], k
        while b:
            hops.append((prev[b], b))
            b = prev[b]
        X = Sn_row.copy()
        for n_, (a, b) in enumerate(reversed(hops)):
            cls_, ca = self.edges[(p_, ray[a], ray[b], cap if b == k else 0)][:2]
            X = apply_outcome(X, ray[a], ray[b], self.reps[cls_], ca)
            if X is None:
                return None
            if n_ < len(hops) - 1:          # the opponent passes: same side to move, en-passant cleared
                X[64], X[69] = 1, 0
        return X

    def predict(self, S, S2, A, use=("memory", "symmetry", "rules", "composition", "count"), coarse="falsify"):
        """Returns (right: bool per item, source: int per item; -1 = abstain -> neural). coarse='count' replaces the
        rule cells by the most frequent outcome of the coarse pattern (the back-off baseline, no falsification)."""
        F, key = chess_raw_keys(S, A)
        Sn, S2n, _ = norm_states(S, S2)
        k2, k3 = _coarse_keys(F)
        n = len(key)
        right = np.zeros(n, bool)
        src = np.full(n, -1, np.int64)
        gks = {name: map_keys(F, name) for name in CL_MAPS}
        for j in range(n):
            o, ca, s_ = None, None, -1
            kj = int(key[j])
            if "memory" in use and kj in self.mem:
                o, ca, s_ = self.reps[self.mem[kj][0]], self.mem[kj][1], 0
            if o is None and "symmetry" in use:
                for name in CL_MAPS:
                    gk = int(gks[name][j])
                    if self.sym_alive.get((name, int(F["pt"][j]))) and gk in self.mem:
                        o, ca, s_ = map_outcome(self.reps[self.mem[gk][0]], name), map_actions(self.mem[gk][1], name), 1
                        break
            if o is None and "rules" in use:
                for lvl, k_ in ((2, int(k2[j])), (3, int(k3[j]))):
                    c = (self.cell2 if lvl == 2 else self.cell3).get(k_) if coarse == "falsify" else self.count_cells[lvl - 2].get(k_)
                    if c is not None:
                        o, ca, s_ = self.reps[c[0]], c[1], lvl
                        break
            if o is not None:
                X = apply_outcome(Sn[j], int(F["fs"][j]), int(F["ts"][j]), o, ca)
                right[j] = X is not None and np.array_equal(X, S2n[j])
                src[j] = s_
                continue
            if "composition" in use and self.comp_alive.get(int(F["pt"][j])):
                X = self._compose(Sn[j], F, j)
                if X is not None:
                    right[j] = np.array_equal(X, S2n[j])
                    src[j] = 4
                    continue
            if "count" in use and coarse == "falsify":   # last symbolic resort: the majority outcome of a dead cell
                for lvl, k_ in ((2, int(k2[j])), (3, int(k3[j]))):
                    c = self.count_cells[lvl - 2].get(k_)
                    if c is not None:
                        X = apply_outcome(Sn[j], int(F["fs"][j]), int(F["ts"][j]), self.reps[c[0]], c[1])
                        right[j] = X is not None and np.array_equal(X, S2n[j])
                        src[j] = 5
                        break
        return right, src

    def fit_counts(self, chunks):
        return self     # the back-off tables are built in fit()


SOURCE_NAMES = {-1: "neural", 0: "memory", 1: "symmetry", 2: "rule G2", 3: "rule G3", 4: "composition", 5: "dead-cell majority"}


def _pool_chunks(DS, idx, chunk=1_000_000):
    for j in _pool_slices(DS, idx, chunk):
        yield np.asarray(DS.pool["S"][j]), np.asarray(DS.pool["S2"][j]), np.asarray(DS.pool["A"][j])


def u_closure_learner(ctx, u):
    """The method against the trained transformer world model and the back-off baseline, every size x test x seed.
    The hybrid answers symbolically whenever it can (memory, symmetry, live rule cells, composition, then the majority
    outcome of a dead cell) and asks the transformer only when no pattern at any level was ever seen. The variant that
    hands dead cells to the transformer is reported as "abstain".
    Pre-registered wins (per system; chess passes with >= 7 of 9):
      W1  hybrid (closure learner + transformer for what it cannot derive) has lower error than the transformer alone:
          cluster-bootstrap CI of (transformer - hybrid) above 0, at the smallest data size on the off-distribution test.
      W2  hybrid beats the back-off hybrid (same memory, coarse outcomes by majority count, no symmetry, no
          composition): CI above 0, off-distribution test, at the SMALLEST size (100 games). That is where the coverage
          law puts the most test moves outside memory, so the only place where the coarse levels can differ.
    Ablations (reported, not judged): without symmetry, without composition, without rule cells."""
    c = ctx.cfg
    dom, s = u.dom, u.sys
    DS = get_ds(ctx, dom, s)
    sizes = planned_sizes(c, dom, s)
    seeds = c["seeds"]["S"]
    nb = c["closure"]["n_boot"]
    rows, learn = [], []
    verdict = {}
    vs = c["closure"].get("verdict_size", {}).get(dom, min(sizes))
    vs = vs if vs in sizes else min(sizes)
    ws = c["closure"].get("w2_size", {}).get(dom, min(sizes))
    ws = ws if ws in sizes else min(sizes)
    w2_row = None
    for size in sizes:
        t0 = time.time()
        idx = np.sort(subset_idx(DOMAINS[dom], DS, size))
        L = ClosureLearner(min_collisions=c["closure"]["min_collisions"], comp_check=c["closure"]["comp_check"])
        L.fit(_pool_chunks(DS, idx))
        fit_s = time.time() - t0
        learn.append(dict(size=size, fit_seconds=fit_s, memory=len(L.mem), cells_G2=len(L.cell2), cells_G3=len(L.cell3),
                          symmetry={f"{a}/{b}": dict(alive=bool(v), **L.sym_stats[(a, b)]) for (a, b), v in L.sym_alive.items()},
                          composition={str(p): dict(alive=bool(L.comp_alive[p]), **L.comp_stats[p]) for p in L.comp_stats}))
        for t in DS.tests:
            T = DS.tests[t]
            arms = {"full": L.predict(T["S"], T["S2"], T["A"]),
                    "backoff": L.predict(T["S"], T["S2"], T["A"], use=("memory", "rules"), coarse="count"),
                    "abstain": L.predict(T["S"], T["S2"], T["A"], use=("memory", "symmetry", "rules", "composition")),
                    "no_symmetry": L.predict(T["S"], T["S2"], T["A"], use=("memory", "rules", "composition", "count")),
                    "no_composition": L.predict(T["S"], T["S2"], T["A"], use=("memory", "symmetry", "rules", "count")),
                    "no_rules": L.predict(T["S"], T["S2"], T["A"], use=("memory", "symmetry", "composition", "count"))}
            model = np.stack([load_eval(ctx, grid_name(dom, s, "S", size, sd))[t]["bin"].astype(float) for sd in seeds])
            m_err = model.mean(0)
            cl = np.asarray(T["block"])
            row = dict(test=t, size=size, transformer_err=float(m_err.mean()), transformer_err_sd=float(model.mean(1).std()))
            for a, (right, src) in arms.items():
                hyb = np.where(src >= 0, (~right).astype(float), m_err)
                row[f"{a}_hybrid_err"] = float(hyb.mean())
                row[f"{a}_alone_err"] = float(np.where(src >= 0, ~right, True).mean())
                row[f"{a}_answered"] = float((src >= 0).mean())
                if a in ("full", "backoff"):
                    row[f"{a}_vs_transformer"] = effect_with_ci(m_err, hyb, cl, cl, n_boot=nb, ratio=False)
            right, src = arms["full"]
            row["by_source"] = {SOURCE_NAMES[k]: dict(share=float((src == k).mean()),
                                                      closure_err=float((~right[src == k]).mean()) if k >= 0 and (src == k).any() else None,
                                                      transformer_err=float(m_err[src == k].mean()) if (src == k).any() else None)
                                for k in SOURCE_NAMES}
            hb = np.where(arms["backoff"][1] >= 0, (~arms["backoff"][0]).astype(float), m_err)
            hf = np.where(src >= 0, (~right).astype(float), m_err)
            row["full_vs_backoff"] = effect_with_ci(hb, hf, cl, cl, n_boot=nb, ratio=False)
            rows.append(row)
            if t == DS.primary_ood and size == vs:
                verdict = row
            if t == DS.primary_ood and size == ws:
                w2_row = row
        log(f"  closure learner {dom}/{s} size {size}: fit {fit_s:.0f} s, total {time.time() - t0:.0f} s")
        del L
        trim_ram()
    w1 = verdict["full_vs_transformer"]["ci95"][0] > 0
    w2 = w2_row["full_vs_backoff"]["ci95"][0] > 0
    out = dict(domain=dom, system=s, W1=bool(w1), W2=bool(w2), pass_=bool(w1 and w2),
               verdict_cell=dict(test=DS.primary_ood, size=vs, w2_size=ws), rows=rows, learner=learn,
               games_to_match=_games_to_match(rows, DS.primary_ood))
    md = closure_report_md(out)
    rel = f"reports/closure/{dom}_{s}.md"
    atomic_write_bytes(ctx.store._lpath(rel), md.encode())
    ctx.store.put(rel)
    out["report"] = rel
    return out


def _games_to_match(rows, test):
    """Data efficiency: for each size n, how many games the transformer needs to reach the hybrid's error at n
    (log-log interpolation of the transformer's curve; None if it never gets there within the grid)."""
    r = sorted([x for x in rows if x["test"] == test], key=lambda x: x["size"])
    sz = np.array([x["size"] for x in r], float)
    te = np.array([x["transformer_err"] for x in r], float)
    out = {}
    for x in r:
        target = x["full_hybrid_err"]
        k = np.flatnonzero(te <= target)
        if not len(k):
            out[str(x["size"])] = None
            continue
        i = k[0]
        if i == 0:
            out[str(x["size"])] = float(sz[0])
            continue
        a, b = np.log(max(te[i - 1], 1e-9)), np.log(max(te[i], 1e-9))
        f = (np.log(max(target, 1e-9)) - a) / (b - a) if b != a else 1.0
        out[str(x["size"])] = float(np.exp(np.log(sz[i - 1]) + f * (np.log(sz[i]) - np.log(sz[i - 1]))))
    return dict(test=test, transformer_games_needed=out,
                ratio={k: (v / float(k) if v else None) for k, v in out.items()})


def closure_report_md(o):
    L = [f"# Closure learner on {o['domain']} / {o['system']}\n\n",
         f"W1 (hybrid beats the transformer): **{_mark(o['W1'])}**. W2 (hybrid beats the back-off hybrid): **{_mark(o['W2'])}**. "
         f"Verdict cell: {o['verdict_cell']}.\n\nGames the transformer needs to match the hybrid (off-distribution test): "
         f"{o['games_to_match']['transformer_games_needed']} (None = not reached within the grid).\n\n## Error of exact next state\n\n",
         md_table([dict(test=r["test"], size=r["size"], transformer=_fmt(r["transformer_err"]), hybrid=_fmt(r["full_hybrid_err"]),
                        alone=_fmt(r["full_alone_err"]), answered=_fmt(r["full_answered"]), backoff_hybrid=_fmt(r["backoff_hybrid_err"]),
                        abstain=_fmt(r["abstain_hybrid_err"]), no_symmetry=_fmt(r["no_symmetry_hybrid_err"]), no_composition=_fmt(r["no_composition_hybrid_err"]),
                        no_rules=_fmt(r["no_rules_hybrid_err"]),
                        gain_ci=_fmt(r["full_vs_transformer"]["ci95"]), vs_backoff_ci=_fmt(r["full_vs_backoff"]["ci95"]))
                   for r in o["rows"]],
                  ["test", "size", "transformer", "hybrid", "alone", "answered", "backoff_hybrid", "abstain", "no_symmetry",
                   "no_composition", "no_rules", "gain_ci", "vs_backoff_ci"]),
         "\n## Where the answers come from (full learner)\n\n",
         md_table([dict(test=r["test"], size=r["size"], source=k, share=_fmt(v["share"]), closure_err=_fmt(v["closure_err"]),
                        transformer_err_same_items=_fmt(v["transformer_err"])) for r in o["rows"] for k, v in r["by_source"].items()],
                  ["test", "size", "source", "share", "closure_err", "transformer_err_same_items"]),
         "\n## What the learner found in training\n\n"]
    for l in o["learner"]:
        L.append(f"Size {l['size']}: {l['memory']} exact patterns, {l['cells_G2']} live G2 cells, {l['cells_G3']} live G3 cells, "
                 f"fit {l['fit_seconds']:.0f} s.\n\n")
        L.append(md_table([dict(cell=k, alive=_mark(v["alive"]), collisions=v["collisions"], agree=v["agree"]) for k, v in l["symmetry"].items()],
                          ["cell", "alive", "collisions", "agree"]))
        L.append(md_table([dict(piece=k, alive=_mark(v["alive"]), tested=v["tested"], right=v["right"]) for k, v in l["composition"].items()],
                          ["piece", "alive", "tested", "right"]) + "\n")
    return "".join(L)


UNIT_FUNCS.update(closure=u_closure_learner)
