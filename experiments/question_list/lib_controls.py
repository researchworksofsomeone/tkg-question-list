# ------------------------------------------------------------------------------- control arms for the day's question list
# Every arm is trained from scratch with the authors' model, loss, schedule and stopping rule. Only the list changes.
# The list of a day and direction is its set of question rows (entity, relation). A wrong name comes from a random
# permutation of all entities that is fixed by (day, direction), never by the training seed. No arm reads an answer.
#   shuffled : every row of the day's list gets a wrong name. Same number of questions and same relations.
#   nine     : only the rows of the nine relations that ICEWS stores twice get a wrong name; all other rows stay true.
#   placebo  : the same number of rows as in `nine`, drawn at random from the other relations, get a wrong name.
#   active   : names are permuted among the entities on the list. Who is active stays true, what they are asked does not.
#   matched  : Re-Temp only. The list of a random day among the 10 earlier days closest in number of questions.
#   empty    : Re-Temp only. No list; every row is zero.
#   aligned  : LogCL only. The true list, in the same code path as LogCL's other controls (below).
#   yesterday: LogCL only. The previous day's list, in that same code path. This is what `strict` means in Re-Temp and DiMNet.
CONTROL_KEY = 20261222
NINE = ("Consult", "Make_a_visit", "Host_a_visit", "Engage_in_negotiation", "Sign_formal_agreement", "Discuss_by_telephone",
        "Meet_at_a_'third'_location", "Provide_military_protection_or_peacekeeping", "Receive_deployment_of_peacekeepers")


def nine_ids(data):
    names = [l.rstrip("\n").split("\t")[0].replace(" ", "_") for l in open(os.path.join(data, "relation2id.txt"), encoding="utf-8")]
    ids = [names.index(n) for n in NINE if n in names]
    if len(ids) != 9:
        raise RuntimeError(f"expected nine relations in {data}, found {len(ids)}")
    return np.array(ids)


def control_names(rows, day, direction, arm, nine, NE, NR):
    """The entity column of a day's question rows (entity, relation, ...) under a control arm."""
    s, rel = rows[:, 0], rows[:, 1] % NR
    if arm in ("aligned", "yesterday"):
        return s.copy()
    rng = np.random.default_rng([CONTROL_KEY, day, direction])
    if arm == "active":
        u, back = np.unique(s, return_inverse=True)
        return rng.permutation(u)[back]
    perm, pick = rng.permutation(NE), np.isin(rel, nine)
    if arm == "shuffled":
        pick = np.ones(len(s), bool)
    elif arm == "placebo":
        other = np.flatnonzero(~pick); k = min(int(pick.sum()), len(other))
        pick = np.zeros(len(s), bool); pick[rng.choice(other, k, replace=False)] = True
    elif arm != "nine":
        raise ValueError(arm)
    return np.where(pick, perm[s], s)


class ReTempControls(ReTempRun):
    """Re-Temp's list input is one row per entity: the mean of the relations the entity is asked about that day."""

    def __init__(self, repo, shims, data, seed, device, arm):
        super().__init__(repo, shims, data, seed, device, arm)
        self.data, self.made = data, {}

    def list_rows(self, i, arm):
        """The two list matrices (forward and inverse questions) that the model receives for day i."""
        import scipy.sparse as sp
        if arm == "released":
            return self.err[i]
        if arm == "strict":
            return self.err[i - 1]
        if arm == "empty":
            return [sp.csr_matrix(x.shape) for x in self.err[i]]
        if arm == "matched":
            size = np.array([len(d) for d in self.days[:i]])
            near = np.argsort(np.abs(size - len(self.days[i])), kind="stable")[:10]
            return self.err[int(np.random.default_rng([CONTROL_KEY, i, 2]).choice(near))]
        if (i, arm) not in self.made:
            nine, out = nine_ids(self.data), []
            for k, x in enumerate((self.days[i], self.inv(self.days[i]))):
                y = x.copy(); y[:, 0] = control_names(x, i, k, arm, nine, self.NE, self.NR)
                out.append(self.m["utils"].get_entity_related_relation(y, self.NE, self.NR))
            self.made[i, arm] = out
        return self.made[i, arm]

    def inputs(self, i, arm):
        import torch
        U = self.m["utils"]
        a = max(0, i - self.args.history_len)
        gl = [U.build_sub_graph(self.NE, self.NR, np.concatenate([d, self.inv(d)]), self.args.gpu) for d in self.days[a:i]]
        return gl, torch.tensor([float(a)], device=self.dev), [U.sparse_mx_to_torch_sparse_tensor(x).to(self.dev) for x in self.list_rows(i, arm)]


LIST_MODELS["retemp"] = ReTempControls
RETEMP_CONTROLS = ("shuffled", "nine", "placebo", "active", "matched", "empty")


def controls_preflight(repo, shims, data, device, log):
    """Before training, on a real day: the control lists have the stated properties, the old arms are unchanged, and one
    training step per control is finite."""
    R, O = ReTempControls(repo, shims, data, 0, device, "released"), ReTempRun(repo, shims, data, 0, device, "released")
    i, nine = min(12, R.n[0] - 1), nine_ids(data)
    for arm in ("released", "strict"):
        if not all((x.to_dense() == y.to_dense()).all() for x, y in zip(R.inputs(i, arm)[2], O.inputs(i, arm)[2])):
            raise RuntimeError(f"controls preflight: the {arm} list differs from the earlier notebooks")
    moved = {}
    for k, x in enumerate((R.days[i], R.inv(R.days[i]))):
        own = np.isin(x[:, 1] % R.NR, nine)
        ch = {a: control_names(x, i, k, a, nine, R.NE, R.NR) != x[:, 0] for a in ("aligned", "shuffled", "nine", "placebo")}
        act = control_names(x, i, k, "active", nine, R.NE, R.NR)
        ok = dict(aligned=not ch["aligned"].any(), shuffled=ch["shuffled"].mean() > .98, nine=own.any() and not ch["nine"][~own].any() and ch["nine"][own].mean() > .9,
                  placebo=not ch["placebo"][own].any() and abs(int(ch["placebo"].sum()) - int(own.sum())) <= 2, active=set(act) == set(x[:, 0]),
                  matched=any((R.list_rows(i, "matched")[k] != R.err[j][k]).nnz == 0 for j in range(i)), empty=R.list_rows(i, "empty")[k].nnz == 0)
        if not all(ok.values()):
            raise RuntimeError(f"controls preflight: {ok}")
        moved = {a: int(v.sum()) for a, v in ch.items()}
    loss = {}
    for arm in RETEMP_CONTROLS:
        R.arm = arm; R.model.train(); loss[arm] = R.train_step(i)
        if not np.isfinite(loss[arm]):
            raise RuntimeError(f"controls preflight: {arm} loss {loss[arm]}")
    log(f"    preflight Re-Temp controls: OK. Of {len(R.days[i])} rows on a real day, renamed: {moved}; first losses " + ", ".join(f"{a} {x:.3f}" for a, x in loss.items()))


LOGCL_CONTROLS = ("aligned", "shuffled", "nine", "placebo", "yesterday")


class LogCLControls(LogCLRun):
    """LogCL's strict path (own subject and relation in the question's gate, all past facts in the global graph) with the
    candidate gates put back. The five arms share every line; only the list differs."""

    def __init__(self, repo, shims, ds, seed, device, arm, log, use_cl=False):
        super().__init__(repo, shims, ds, seed, device, "strict" if arm in LOGCL_CONTROLS else arm, log, use_cl)
        self.arm, self.day = arm, None
        self.nine = nine_ids(os.path.join(repo, "data", ds)) if arm in LOGCL_CONTROLS else None
        self.all_days = self.train + self.valid + self.test

    def gates(self, base, trip, day, direction, arm):
        """Their query_mask: for every entity on the list, w1(entity, mean of the distinct relations it is asked about)."""
        import torch
        m, R2 = self.model, 2 * self.NR
        x = trip.cpu().numpy()
        if arm == "yesterday":
            x = self.directions(self.all_days[day - 1])[direction] if day else x[:0]
        u = np.unique(control_names(x, day, direction, arm, self.nine, self.NE, self.NR) * R2 + x[:, 1])
        s, r = (torch.from_numpy(v).to(self.dev) for v in (u // R2, u % R2))
        n = torch.zeros(self.NE, device=self.dev).index_add(0, s, torch.ones(len(s), device=self.dev))
        mean = torch.zeros(self.NE, m.h_dim, device=self.dev).index_add(0, s, m.emb_rel[r]) / n.clamp(min=1)[:, None]
        on = torch.nonzero(n)[:, 0]
        return torch.zeros(self.NE, m.h_dim, device=self.dev).index_put((on,), m.w1(torch.cat([base[on], mean[on]], 1)))

    def gated_scores(self, trip, graph, k, glist, train, day, direction, arm):
        import torch
        import torch.nn.functional as F
        m, R2 = self.model, 2 * self.NR
        uq, back = torch.unique(trip[:, 0] * R2 + trip[:, 1], return_inverse=True)
        us, ur = torch.div(uq, R2, rounding_mode="floor"), uq % R2
        base = m.dynamic_emb
        if train:
            base = m.w4(torch.cat([m.dynamic_emb, torch.cos(m.weight_t2 * 0 + m.bias_t2).repeat(self.NE, 1)], 1))
        own = m.w1(torch.cat([base[us], m.emb_rel[ur]], 1))
        gate = self.gates(base, trip, day, direction, arm)
        seen = []
        hook = m.w2.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0]))
        try:
            cand, _, r_emb, _, _, steps, _ = m.forward(graph, k, gate, glist, self.static, True)
        finally:
            hook.remove()
        assert len(seen) == len(steps) == len(glist)
        att = torch.stack([F.softmax(m.w2(own + (c - gate)[us]), 1) * h[us] for c, h in zip(seen, steps)]).mean(0)
        subj = F.normalize(att) + steps[-1][us]
        subj = F.normalize(subj) if m.layer_norm else subj
        his = F.normalize(F.softmax(m.w5(own + m.his_ent[us]), 1) * m.his_ent[us])
        sc, _ = m.decoder_ob.forward(subj, r_emb, torch.stack([back, trip[:, 1], trip[:, 2]], 1), his, m.pre_weight, m.pre_type,
                                     partial_embeding=torch.tanh(cand))
        return torch.log(F.softmax(sc, 1))

    def graph(self, k, trip, fwd_subjects, arm):
        return super().graph(k, trip, fwd_subjects, "strict" if arm in LOGCL_CONTROLS else arm)

    def strict_scores(self, trip, graph, k, glist, train):
        """train_step and evaluate of the parent call this for every arm but `released`. In evaluation k counts from 0."""
        if self.day is None:
            return super().strict_scores(trip, graph, k, glist, train)
        first, arm = self.day
        return self.gated_scores(trip, graph, k, glist, train, first + k, int(trip[0, 1] >= self.NR), arm)

    def train_step(self, k):
        self.day = (0, self.arm) if self.arm in LOGCL_CONTROLS else None
        return super().train_step(k)

    def evaluate(self, split, arm=None, limit=None):
        arm = arm or self.arm
        self.day = (len(self.train) + (0 if split == "valid" else len(self.valid)), arm) if arm in LOGCL_CONTROLS else None
        return super().evaluate(split, "strict" if arm in LOGCL_CONTROLS else arm, limit)


def logcl_controls_preflight(repo, shims, ds, log, device):
    """Before training, on a real day: with a single question, `aligned` equals the released predict() for every entity;
    `aligned` changes when the other questions are removed; `shuffled` differs from `aligned`; the gates of `aligned`
    equal the ones their code builds; one training step per arm is finite."""
    import torch
    R = LogCLControls(repo, shims, ds, 0, device, "aligned", log)
    k = min(40, len(R.train) - 1)
    fwd, inv = R.directions(R.train[k])
    gl, d = R.glist(R.train[max(0, k - 7):k]), dict(one=0.0, day=0.0, gate=0.0, shuffle=0.0)
    R.model.eval()
    with torch.no_grad():
        for q, trip in enumerate((fwd, inv)):
            g, t = R.graph(k, trip, fwd[:, 0], "strict"), torch.from_numpy(trip).long().to(R.dev)
            mask, fw = [], R.model.forward

            def spy(graph, tid, gate, *a):
                mask.append(gate); return fw(graph, tid, gate, *a)
            R.model.forward = spy
            try:
                R.model.predict(R.pairs(trip), g, 0, gl, R.NR, R.static, t, True)
            finally:
                del R.model.forward
            d["gate"] = max(d["gate"], (mask[0] - R.gates(R.model.dynamic_emb, t, k, q, "aligned")).abs().max().item())
            a, s = (R.gated_scores(t, g, 0, gl, False, k, q, x).exp() for x in ("aligned", "shuffled"))
            d["shuffle"] = max(d["shuffle"], (a - s).abs().max().item())
            if (np.unique(R.directions(R.train[k - 1])[q][:, 0]).tolist() !=
                    torch.nonzero(R.gates(R.model.dynamic_emb, t, k, q, "yesterday").abs().sum(1))[:, 0].tolist()):
                raise RuntimeError("LogCL controls preflight: the gates of `yesterday` are not the previous day's subjects")
            for x in ("nine", "placebo", "yesterday"):
                d[x] = max(d.get(x, 0.0), (a - R.gated_scores(t, g, 0, gl, False, k, q, x).exp()).abs().max().item())
            for j in range(3):
                one = R.model.predict(R.pairs(trip[j:j + 1]), g, 0, gl, R.NR, R.static, t[j:j + 1], True)[1][0].exp()
                al = R.gated_scores(t[j:j + 1], g, 0, gl, False, k, q, "aligned")[0].exp()
                d["one"] = max(d["one"], (one - al).abs().max().item()); d["day"] = max(d["day"], (al - a[j]).abs().max().item())
    if d["gate"] > 1e-5 or d["one"] > 1e-4 or not min(d["day"], d["shuffle"], d["nine"], d["placebo"], d["yesterday"]) > 10 * max(d["one"], 1e-7):
        raise RuntimeError(f"LogCL controls preflight: {d}")
    loss = {}
    for arm in LOGCL_CONTROLS:
        R.arm = arm; R.model.train(); loss[arm] = R.train_step(5)
        if not np.isfinite(loss[arm]):
            raise RuntimeError(f"LogCL controls preflight: {arm} loss {loss[arm]}")
    log(f"    preflight LogCL controls: OK. Gates equal theirs ({d['gate']:.1e}); aligned = released with one question ({d['one']:.1e}); "
        f"the day's list changes aligned by {d['day']:.1e}; wrong names change it by {d['shuffle']:.1e} (all), {d['nine']:.1e} (nine), {d['placebo']:.1e} (placebo); yesterday's list changes it by {d['yesterday']:.1e}; first losses {loss}")


LogCLRun = LogCLControls   # run_logcl and logcl_preflight look this name up when they run; released and strict are unchanged

ONE_COPY_18 = "ICEWS14s"   # a folder name their loader accepts and their release does not ship; it holds ICEWS18 with one row per event
ONE_COPY_18_SHA = {"train.txt": "0cda8af38ba73f22", "valid.txt": "fd7cf3bd277c9334", "test.txt": "379571df00ffbb52"}   # our released files


def make_one_copy_18(repo, log):
    """ICEWS18 with one row per event: the same rule and seed as make_one_copy, checked against the files we release."""
    import hashlib
    src, dst = (os.path.join(repo, "data", x) for x in ("ICEWS18", ONE_COPY_18))
    names = [l.rstrip("\n").split("\t")[0].replace(" ", "_") for l in open(os.path.join(src, "relation2id.txt"), encoding="utf-8")]
    sym = [names.index(n) for n in ("Consult", "Engage_in_negotiation", "Sign_formal_agreement", "Discuss_by_telephone", "Meet_at_a_'third'_location")]
    swap = {names.index("Host_a_visit"): names.index("Make_a_visit"),
            names.index("Receive_deployment_of_peacekeepers"): names.index("Provide_military_protection_or_peacekeeping")}
    os.makedirs(dst, exist_ok=True); rng, sizes = np.random.default_rng(163), {}
    for f in ("stat.txt", "entity2id.txt", "relation2id.txt", "e-w-graph.txt"):
        shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
    for n in ("train", "valid", "test"):
        b = np.unique(np.loadtxt(os.path.join(src, n + ".txt"), dtype=np.int64)[:, :4], axis=0); k = len(b); every = [b.copy()]
        for h, m in swap.items():
            x = b[:, 1] == h; b[x] = np.c_[b[x, 2], np.full(x.sum(), m), b[x, 0], b[x, 3]]
        b = np.unique(b, axis=0); y = np.isin(b[:, 1], sym); c = b[y]; every += [b, c[:, [2, 1, 0, 3]]]
        c = np.unique(np.c_[np.minimum(c[:, 0], c[:, 2]), c[:, 1], np.maximum(c[:, 0], c[:, 2]), c[:, 3]], axis=0)
        f = rng.random(len(c)) < .5; c[f] = c[f][:, [2, 1, 0, 3]]; b = np.concatenate([b[~y], c])
        out = os.path.join(dst, n + ".txt")
        np.savetxt(out, b[np.lexsort((b[:, 2], b[:, 1], b[:, 0], b[:, 3]))], fmt="%d", delimiter="\t"); sizes[n] = (k, len(b))
        if hashlib.sha256(open(out, "rb").read()).hexdigest()[:16] != ONE_COPY_18_SHA[n + ".txt"]:
            raise RuntimeError(f"one-row ICEWS18: {n}.txt differs from the released file")
        if n != "train":
            every = np.unique(np.concatenate(every), axis=0)
            if not {tuple(x) for x in b.tolist()} <= {tuple(x) for x in every.tolist()}:
                raise RuntimeError(f"one-row ICEWS18: the {n} filter misses a kept row")
            np.savetxt(os.path.join(dst, n + "_filter.txt"), every[np.argsort(every[:, 3], kind="stable")], fmt="%d", delimiter="\t")
    log(f"    one-row ICEWS18 written and equal to the released files: rows before and after {sizes}")
