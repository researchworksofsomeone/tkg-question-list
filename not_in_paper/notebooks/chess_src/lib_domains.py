# ======================================================================================================
# DOMAIN ADAPTERS: one interface for the four domains, so every hypothesis test is the same code.
#   load(ctx, system)              -> DS with pool / tests / sel (patterns, blocks, controls, strata, inputs)
#   train(ctx, DS, idx, mk, seed, steps, tag, ck) -> model, info
#   evaluate(ctx, DS, model, test) -> dict(err (primary), bin (0/1 error), conf (higher = surer), pid)
# ======================================================================================================
def _take(d, idx):
    return {k: (v[idx] if hasattr(v, "__len__") and len(v) == len(d["block"]) else v) for k, v in d.items()}


def _onehot(x, n):
    o = np.zeros((len(x), n), np.float32)
    o[np.arange(len(x)), np.clip(np.asarray(x, int), 0, n - 1)] = 1
    return o


def block_ranks(block):
    """Rank of each item's block in order of first appearance (data-size subsets keep the first n blocks)."""
    u, first = np.unique(block, return_index=True)
    order = u[np.argsort(first)]
    rank = np.empty(len(u), np.int64)
    rank[np.searchsorted(u, order)] = np.arange(len(u))
    return rank[np.searchsorted(u, block)]


# ------------------------------------------------------------------------------------------------ chess
class ChessDomain:
    name = "chess"
    binary = True

    def systems(self, cfg):
        return list(cfg["chess"]["systems"])

    def prepare(self, ctx, system):
        c = ctx.cfg["chess"]
        root = os.path.join(ctx.work, "data", "chess", system)
        if all(os.path.exists(os.path.join(root, s, "S.npy")) for s in ("pool", "test_human", "test_rand", "sel")):
            return dict(cached=True)
        n = c["n_games"].get(system, c["n_games"]["default"])
        return build_chess_system(ctx, system, n, c["n_rand_positions"], c["n_sel_positions"], c["holdout_frac"],
                                  ctx.workers)

    def data_rel(self, system):
        return f"data/chess/{system}"

    def _ctrl(self, d):
        c = np.asarray(d["ctrl"], np.float32)
        piece = _onehot(c[:, 0], PIECE_CTRL)
        flags = np.stack([(c[:, 4].astype(int) >> k) & 1 for k in range(3)], 1).astype(np.float32)
        return np.hstack([piece, c[:, 1:3], c[:, 3:4], flags, c[:, 5:6]]), c[:, 0].astype(np.int16)

    def load(self, ctx, system):
        root = os.path.join(ctx.work, "data", "chess", system)
        DS = SimpleNamespace(domain="chess", system=system, binary=True)
        DS.pool = load_arrays(os.path.join(root, "pool"))
        DS.pool["rank"] = block_ranks(np.asarray(DS.pool["block"]))
        DS.tests = {}
        cap = ctx.cfg["chess"]["max_test_items"]
        for t in ("test_human", "test_rand"):
            d = load_arrays(os.path.join(root, t))
            n = len(d["block"])
            if n > cap:
                keep = np.sort(np.random.default_rng(7).choice(n, cap, replace=False))
                d = {k: np.asarray(v[keep]) for k, v in d.items()}
            else:
                d = {k: np.asarray(v) for k, v in d.items()}
            DS.tests[t] = d
        DS.sel = {k: np.asarray(v) for k, v in load_arrays(os.path.join(root, "sel")).items()}
        for d in [DS.pool] + list(DS.tests.values()):
            if "ctrlm" not in d:
                d["ctrlm"], d["strata"] = self._ctrl(d)
        DS.primary_ood, DS.id_test, DS.ood_tests = "test_rand", "test_human", ["test_rand"]
        DS.n_blocks = int(DS.pool["rank"].max()) + 1
        DS.size_grid = [s for s in ctx.cfg["chess"]["sizes"] if s <= DS.n_blocks] or [DS.n_blocks]
        if ctx.cfg["chess"]["sizes"][-1] > DS.n_blocks and DS.n_blocks not in DS.size_grid:
            DS.size_grid.append(DS.n_blocks)
        return DS

    def steps_for(self, ctx, n_items, mk):
        c = ctx.cfg["chess"]["train"]
        return int(np.clip(c["epochs"] * n_items / c["batch"], c["min_steps"], c["max_steps"][mk]))

    def train(self, ctx, DS, idx, mk, seed, steps, tag, ck):
        c = ctx.cfg["chess"]
        seed_all(seed)
        d = dev()
        idx = np.sort(np.asarray(idx))
        ram_guard(len(idx) * 170 / 1e9, f"{tag}: training arrays")
        S = torch.empty((len(idx), N_STATE), dtype=torch.uint8, device=d)
        A = torch.empty((len(idx), 3), dtype=torch.uint8, device=d)
        S2 = torch.empty((len(idx), N_STATE), dtype=torch.uint8, device=d)
        for i in range(0, len(idx), 1_000_000):  # chunked copy: never a second full copy in RAM
            j = idx[i:i + 1_000_000]
            S[i:i + len(j)] = torch.from_numpy(np.asarray(DS.pool["S"][j]))
            A[i:i + len(j)] = torch.from_numpy(np.asarray(DS.pool["A"][j]))
            S2[i:i + len(j)] = torch.from_numpy(np.asarray(DS.pool["S2"][j]))
        model = ChessWM(**c["models"][mk])
        g = torch.Generator(device=d)
        g.manual_seed(seed)
        B = c["train"]["batch"]

        def batch_fn(step):
            k = torch.randint(0, len(idx), (B,), device=d, generator=g)
            return S[k], A[k], S2[k]

        def loss_fn(m, b):
            logits = m(b[0], b[1])
            return F.cross_entropy(logits.reshape(-1, STATE_VOCAB).float(), b[2].reshape(-1).long())

        info = train_loop(model, batch_fn, loss_fn, steps, c["train"]["lr"][mk], ck[0], ctx.store, ck[1],
                          deadline=ctx.deadline, tag=tag, log_every=getattr(ctx, "log_every", 500), gen=g)
        del S, A, S2
        gpu_free()
        return model, info

    @torch.inference_mode()
    def evaluate(self, ctx, DS, model, test):
        d = dev()
        T = DS.tests[test]
        model.eval().to(d)
        err, conf, pid = [], [], []
        for i in range(0, len(T["block"]), 4096):
            S = torch.from_numpy(np.asarray(T["S"][i:i + 4096])).to(d)
            A = torch.from_numpy(np.asarray(T["A"][i:i + 4096])).to(d)
            S2 = torch.from_numpy(np.asarray(T["S2"][i:i + 4096])).to(d)
            with torch.autocast(device_type=d.type, dtype=torch.bfloat16, enabled=d.type == "cuda"):
                lg = model(S, A).float()
            lp = F.log_softmax(lg, -1)
            pr = lg.argmax(-1)
            ok = (pr == S2.long()).all(1)
            err.append((~ok).cpu().numpy())
            conf.append(lp.max(-1).values.sum(1).cpu().numpy())
            pid.append((pr.cpu().numpy().astype(np.int64) * (np.arange(N_STATE) % 7 + 1)).sum(1))
        e = np.concatenate(err).astype(np.float32)
        model.train()
        return dict(err=e, bin=e.astype(np.uint8), conf=np.concatenate(conf).astype(np.float32), pid=np.concatenate(pid))


# ------------------------------------------------------------------------------------------------ environment
class EnvDomain:
    """Rivers (system 'rivers') and air (system 'beijing')."""
    binary = False

    def __init__(self, name):
        self.name = name

    def systems(self, cfg):
        return ["rivers"] if self.name == "hydro" else ["beijing"]

    def prepare(self, ctx, system):
        if self.name == "hydro":
            return build_caravan(ctx, tuple(ctx.cfg["hydro"]["subsets"]))
        return build_beijing(ctx)

    def data_rel(self, system):
        return "data/hydro" if self.name == "hydro" else "data/air"

    # ---- loading: builds item sets, regimes, clusters, controls
    def load(self, ctx, system):
        c = ctx.cfg[self.name]
        DS = SimpleNamespace(domain=self.name, system=system, binary=False)
        rng = np.random.default_rng(c["split_seed"])
        if self.name == "hydro":
            Dm, cols, scols = load_hydro(ctx, c["subsets"][0])
            U = Dm.dyn.shape[0]
            perm = rng.permutation(U)
            n_pub = int(round(c["pub_frac"] * U))
            pub, tr = np.sort(perm[:n_pub]), np.sort(perm[n_pub:])
            ti = lambda ymd: time_index(Dm, *ymd)
            pool = valid_items(Dm, tr, ti(c["train_period"][0]), ti(c["train_period"][1]))
            test_id = valid_items(Dm, tr, ti(c["test_period"][0]), ti(c["test_period"][1]))
            test_pub = valid_items(Dm, pub, ti(c["test_period"][0]), ti(c["test_period"][1]))
            sel = valid_items(Dm, pub, ti(c["sel_period"][0]), ti(c["sel_period"][1]), need_target=False)
            regime_fn = hydro_regime
            DS.data = {"main": Dm}
            tests = {"test_id": ("main", test_id), "test_pub": ("main", test_pub)}
            if len(c["subsets"]) > 1:
                Dg, colsg, scolsg = load_hydro(ctx, c["subsets"][1])
                if colsg == cols and scolsg == scols:
                    gb = valid_items(Dg, np.arange(Dg.dyn.shape[0]), time_index(Dg, *c["test_period"][0]),
                                     time_index(Dg, *c["test_period"][1]))
                    DS.data["gb"] = Dg
                    tests["test_gb"] = ("gb", gb)
                else:
                    log(f"  hydro: {c['subsets'][1]} columns differ from {c['subsets'][0]}; cross-continent test skipped")
            DS.primary_ood, DS.id_test = "test_id", "test_id"
            DS.ood_tests = [t for t in ("test_pub", "test_gb") if t in tests]
            static_all = {k: D.static for k, D in DS.data.items()}
        else:
            Dm, cols = load_air(ctx)
            U = Dm.dyn.shape[0]
            perm = rng.permutation(U)
            held, tr = np.sort(perm[:c["n_heldout_stations"]]), np.sort(perm[c["n_heldout_stations"]:])
            def ti(ymd):
                k = Dm.times[:, 0] * 10000 + Dm.times[:, 1] * 100 + Dm.times[:, 2]
                return int(np.searchsorted(k, ymd[0] * 10000 + ymd[1] * 100 + ymd[2]))
            pool = valid_items(Dm, tr, ti(c["train_period"][0]), ti(c["train_period"][1]))
            test_id = valid_items(Dm, tr, ti(c["test_period"][0]), ti(c["test_period"][1]))
            test_st = valid_items(Dm, held, ti(c["test_period"][0]), ti(c["test_period"][1]))
            sel = valid_items(Dm, held, ti(c["train_period"][0]), ti(c["train_period"][1]), need_target=False)
            regime_fn = air_regime
            DS.data = {"main": Dm}
            tests = {"test_id": ("main", test_id), "test_station": ("main", test_st)}
            DS.primary_ood, DS.id_test, DS.ood_tests = "test_id", "test_id", ["test_station"]
            static_all = None
        DS.cols, DS.regime_fn = cols, regime_fn
        # clusters of units (G2): k-means on static attributes (rivers) or on mean training inputs (air)
        Dm = DS.data["main"]
        if self.name == "hydro":
            feats = np.nan_to_num(Dm.static)
            mu, sd = feats[tr].mean(0), feats[tr].std(0) + 1e-6
            C = _kmeans((feats[tr] - mu) / sd, c["n_clusters"], seed=c["split_seed"])
            DS.cluster = {"main": _assign((feats - mu) / sd, C)}
            if "gb" in DS.data:
                fg = np.nan_to_num(DS.data["gb"].static)
                DS.cluster["gb"] = _assign((fg - mu) / sd, C)
        else:
            t_hi = ti(c["train_period"][1])
            feats = np.nanmean(Dm.dyn[:, :t_hi, :], 1)
            mu, sd = feats[tr].mean(0), feats[tr].std(0) + 1e-6
            C = _kmeans((feats[tr] - mu) / sd, c["n_clusters"], seed=c["split_seed"])
            DS.cluster = {"main": _assign((feats - mu) / sd, C)}
        # regimes and patterns
        reg, R, thr, ctrl = regime_fn(Dm, pool, cols, None)
        DS.thr, DS.R = thr, R

        def pack(key, items):
            D = DS.data[key]
            r, _, _, ct = regime_fn(D, items, cols, thr)
            pat = ts_patterns(items, r, R, DS.cluster[key])
            if key != "main":   # other continent: unit ids must not collide with the main set
                pat[:, 0] += 500_000_000_000
            if self.name == "hydro":
                wy = D.times[items[:, 1], 0] + (D.times[items[:, 1], 1] >= 10)
                block = items[:, 0].astype(np.int64) * 10000 + wy
            else:
                week = items[:, 1] // (24 * 7)
                block = items[:, 0].astype(np.int64) * 100000 + week
            if key != "main":
                block += 10 ** 12
            st = D.static[items[:, 0]] if D.static.shape[1] else np.zeros((len(items), 0), np.float32)
            cm = np.hstack([ct, np.nan_to_num(st)]).astype(np.float32)
            return dict(items=items, key=key, pat=pat, block=block, ctrlm=cm,
                        strata=DS.cluster[key][items[:, 0]].astype(np.int16))

        DS.pool = pack("main", pool)
        DS.pool["rank"] = block_ranks(DS.pool["block"])
        DS.tests = {t: pack(k, it) for t, (k, it) in tests.items()}
        DS.sel = pack("main", sel)
        DS.n_blocks = int(DS.pool["rank"].max()) + 1
        # data-size grid = number of training UNITS (basins / stations-weeks) - see subset()
        DS.size_grid = list(c["sizes"])
        # normalisation (training pool only)
        x = Dm.dyn[pool[:, 0], pool[:, 1]]
        DS.mu, DS.sd = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6
        if self.name == "hydro":
            s = np.nan_to_num(Dm.static[tr])
            DS.smu, DS.ssd = s.mean(0), s.std(0) + 1e-6
            q = Dm.tgt[pool[:, 0], pool[:, 1]]
            DS.qmu, DS.qsd = float(np.nanmean(q)), float(np.nanstd(q) + 1e-6)
            DS.qstd_unit = {k: np.nanstd(D.tgt, 1) + 1e-3 for k, D in DS.data.items()}
        else:
            y = Dm.tgt[pool[:, 0], pool[:, 1]]
            DS.ymu, DS.ysd = float(np.nanmean(y)), float(np.nanstd(y) + 1e-6)
        DS.train_units = tr
        return DS

    def subset(self, DS, size):
        """hydro: first `size` training basins (seeded order); air: first `size` fraction of weeks per station."""
        if self.name == "hydro":
            order = np.random.default_rng(11).permutation(DS.train_units)[:int(size)]
            return np.where(np.isin(DS.pool["items"][:, 0], order))[0]
        r = DS.pool["rank"]
        return np.where(r < max(1, int(round(size * DS.n_blocks))))[0]

    def steps_for(self, ctx, n_items, mk):
        c = ctx.cfg[self.name]["train"]
        return int(np.clip(c["epochs"] * n_items / c["batch"], c["min_steps"], c["max_steps"][mk]))

    def _gpu_data(self, DS):
        d = dev()
        if getattr(DS, "_gpu", None) is None:
            DS._gpu = {}
            for k, D in DS.data.items():
                x = (np.nan_to_num(D.dyn) - DS.mu) / DS.sd
                x = np.nan_to_num(x).astype(np.float32)
                st = ((np.nan_to_num(D.static) - DS.smu) / DS.ssd).astype(np.float32) if self.name == "hydro" else None
                DS._gpu[k] = dict(x=torch.from_numpy(x).to(d), st=None if st is None else torch.from_numpy(st).to(d),
                                  y=torch.from_numpy(np.nan_to_num(D.tgt).astype(np.float32)).to(d), L=D.L, H=D.H)
        return DS._gpu

    def _windows(self, G, items_t):
        u, t = items_t[:, 0].long(), items_t[:, 1].long()
        L = G["L"]
        tt = t.view(-1, 1) + torch.arange(-L + 1, 1, device=t.device).view(1, -1)
        x = G["x"][u.view(-1, 1), tt]
        if G["st"] is not None:
            x = torch.cat([x, G["st"][u].unsqueeze(1).expand(-1, L, -1)], -1)
        return x

    def _target(self, G, items_t, DS):
        u, t = items_t[:, 0].long(), items_t[:, 1].long()
        if G["H"] == 1:
            return ((G["y"][u, t] - DS.qmu) / DS.qsd).unsqueeze(1)
        tt = t.view(-1, 1) + torch.arange(1, G["H"] + 1, device=t.device).view(1, -1)
        return (G["y"][u.view(-1, 1), tt] - DS.ymu) / DS.ysd

    def train(self, ctx, DS, idx, mk, seed, steps, tag, ck):
        c = ctx.cfg[self.name]
        seed_all(seed)
        d = dev()
        G = self._gpu_data(DS)["main"]
        it = torch.from_numpy(DS.pool["items"][np.sort(idx)]).to(d)
        n_in = G["x"].shape[2] + (G["st"].shape[1] if G["st"] is not None else 0)
        model = TSModel(n_in, c["models"][mk]["hidden"], G["H"], c["models"][mk].get("dropout", 0.3))
        g = torch.Generator(device=d)
        g.manual_seed(seed)
        B = c["train"]["batch"]
        if self.name == "hydro":
            w = torch.from_numpy((1.0 / (DS.qstd_unit["main"] / DS.qsd + 0.1) ** 2).astype(np.float32)).to(d)

        def batch_fn(step):
            k = torch.randint(0, len(it), (B,), device=d, generator=g)
            b = it[k]
            return self._windows(G, b), self._target(G, b, DS), b

        def loss_fn(m, b):
            p = m(b[0]).float()
            if self.name == "hydro":
                return ((p - b[1]) ** 2 * w[b[2][:, 0].long()].unsqueeze(1)).mean()
            return F.mse_loss(p, b[1])

        info = train_loop(model, batch_fn, loss_fn, steps, c["train"]["lr"], ck[0], ctx.store, ck[1],
                          deadline=ctx.deadline, tag=tag, log_every=getattr(ctx, "log_every", 500), gen=g)
        return model, info

    @torch.inference_mode()
    def evaluate(self, ctx, DS, model, test):
        d = dev()
        T = DS.tests[test]
        G = self._gpu_data(DS)[T["key"]]
        model.eval().to(d)
        preds = []
        it = torch.from_numpy(T["items"]).to(d)
        for i in range(0, len(it), 4096):
            preds.append(model(self._windows(G, it[i:i + 4096])).float().cpu().numpy())
        P = np.concatenate(preds)
        D = DS.data[T["key"]]
        u, t = T["items"][:, 0], T["items"][:, 1]
        if self.name == "hydro":
            qhat = P[:, 0] * DS.qsd + DS.qmu
            e = np.abs(qhat - D.tgt[u, t]) / DS.qstd_unit[T["key"]][u]
            point = qhat
        else:
            tt = t[:, None] + np.arange(1, D.H + 1)[None]
            yhat = P * DS.ysd + DS.ymu
            e = np.abs(yhat - D.tgt[u[:, None], tt]).mean(1)
            point = yhat.mean(1)
        model.train()
        e = e.astype(np.float32)
        thr = np.quantile(e, 0.9)
        return dict(err=e, bin=(e >= thr).astype(np.uint8), conf=np.zeros(len(e), np.float32), pid=point.astype(np.float32))


# ------------------------------------------------------------------------------------------------ chemistry
class ChemDomain:
    name = "chem"
    binary = True
    PAD, BOS, EOS, UNK = 0, 1, 2, 3

    def systems(self, cfg):
        return ["uspto"]

    def prepare(self, ctx, system):
        return build_uspto(ctx, ctx.workers)

    def data_rel(self, system):
        return "data/chem"

    def _vocab(self, ctx, DS):
        path = os.path.join(ctx.work, "data", "chem", "vocab.json")
        v = jload(path)
        if v is None:
            from collections import Counter
            cnt = Counter()
            for s in list(DS.pool["src"]) + list(DS.pool["tgt"]):
                cnt.update(smiles_tokens(str(s)))
            v = ["<pad>", "<bos>", "<eos>", "<unk>"] + [t for t, _ in cnt.most_common()]
            jdump(v, path)
        return v

    def _encode(self, strings, L, bos=False):
        out = np.zeros((len(strings), L), np.int16)
        too_long = np.zeros(len(strings), bool)
        for i, s in enumerate(strings):
            ids = [self.stoi.get(t, self.UNK) for t in smiles_tokens(str(s))]
            if bos:
                ids = [self.BOS] + ids + [self.EOS]
            if len(ids) > L:
                too_long[i] = True
                ids = ids[:L]
            out[i, :len(ids)] = ids
        return out, too_long

    def load(self, ctx, system):
        c = ctx.cfg["chem"]
        DS = SimpleNamespace(domain="chem", system=system, binary=True)
        DS.pool = load_chem(ctx, "pool")
        T = load_chem(ctx, "test")
        if len(T["block"]) > c["max_test_items"]:  # greedy decoding is the slow part; a fixed random subset
            T = _take(T, np.sort(np.random.default_rng(7).choice(len(T["block"]), c["max_test_items"], replace=False)))
        DS.tests = {"test": T}
        DS.sel = load_chem(ctx, "sel")
        self.vocab = self._vocab(ctx, DS)
        self.stoi = {t: i for i, t in enumerate(self.vocab)}
        for d in [DS.pool, DS.sel] + list(DS.tests.values()):
            d["X"], lx = self._encode(d["src"], c["max_src"])
            d["Y"], ly = self._encode(d["tgt"], c["max_tgt"], bos=True)
            d["too_long"] = lx | ly
            cm = np.asarray(d["ctrl"], np.float32)
            d["ctrlm"] = np.hstack([np.log1p(cm), _onehot(np.minimum(cm[:, 2], 5), 6)]).astype(np.float32)
        DS.pool["rank"] = np.arange(len(DS.pool["block"]))
        DS.primary_ood, DS.id_test, DS.ood_tests = "test", "test", ["test"]
        DS.n_blocks = len(DS.pool["block"])
        DS.size_grid = [s for s in c["sizes"] if s <= DS.n_blocks] or [DS.n_blocks]
        return DS

    def steps_for(self, ctx, n_items, mk):
        c = ctx.cfg["chem"]["train"]
        return int(np.clip(c["epochs"] * n_items / c["batch"], c["min_steps"], c["max_steps"][mk]))

    def train(self, ctx, DS, idx, mk, seed, steps, tag, ck):
        c = ctx.cfg["chem"]
        seed_all(seed)
        d = dev()
        idx = np.sort(idx)
        idx = idx[~DS.pool["too_long"][idx]]
        X = torch.from_numpy(DS.pool["X"][idx].astype(np.int64)).to(d)
        Y = torch.from_numpy(DS.pool["Y"][idx].astype(np.int64)).to(d)
        model = Seq2Seq(len(self.vocab), **c["models"][mk], max_len=max(c["max_src"], c["max_tgt"]) + 2)
        g = torch.Generator(device=d)
        g.manual_seed(seed)
        B = c["train"]["batch"]

        def batch_fn(step):
            k = torch.randint(0, len(X), (B,), device=d, generator=g)
            x, y = X[k], Y[k]
            lx = int(x.ne(0).sum(1).max())
            ly = int(y.ne(0).sum(1).max())
            return x[:, :lx], y[:, :ly]

        def loss_fn(m, b):
            x, y = b
            lg = m(x, y[:, :-1])
            return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), y[:, 1:].reshape(-1), ignore_index=0,
                                   label_smoothing=0.0)

        info = train_loop(model, batch_fn, loss_fn, steps, c["train"]["lr"][mk], ck[0], ctx.store, ck[1],
                          deadline=ctx.deadline, tag=tag, log_every=getattr(ctx, "log_every", 500), gen=g)
        del X, Y
        gpu_free()
        return model, info

    @torch.inference_mode()
    def evaluate(self, ctx, DS, model, test):
        c = ctx.cfg["chem"]
        d = dev()
        T = DS.tests[test]
        model.eval().to(d)
        n = len(T["block"])
        err = np.ones(n, np.float32)
        conf = np.full(n, -1e9, np.float32)
        pid = np.zeros(n, np.int64)
        Lmax = c["max_tgt"]
        for i in range(0, n, c["eval_batch"]):
            x = torch.from_numpy(T["X"][i:i + c["eval_batch"]].astype(np.int64)).to(d)
            x = x[:, :max(1, int(x.ne(0).sum(1).max()))]
            with torch.autocast(device_type=d.type, dtype=torch.bfloat16, enabled=d.type == "cuda"):
                mem = model.encode(x)
                ys = torch.full((len(x), 1), self.BOS, dtype=torch.long, device=d)
                lp = torch.zeros(len(x), device=d)
                done = torch.zeros(len(x), dtype=torch.bool, device=d)
                for _ in range(Lmax - 1):
                    lg = model.decode(mem, x, ys)[:, -1].float()
                    logp = F.log_softmax(lg, -1)
                    nxt = logp.argmax(-1)
                    lp += torch.where(done, torch.zeros_like(lp), logp.max(-1).values)
                    nxt = torch.where(done, torch.zeros_like(nxt), nxt)
                    ys = torch.cat([ys, nxt.unsqueeze(1)], 1)
                    done |= nxt.eq(self.EOS)
                    if bool(done.all()):
                        break
            ys = ys.cpu().numpy()
            lens = (ys != 0).sum(1)
            for j in range(len(ys)):
                toks = []
                for t in ys[j, 1:]:
                    if t in (self.EOS, self.PAD):
                        break
                    toks.append(self.vocab[t])
                pred = "".join(toks)
                cp = canon(pred)
                k = i + j
                err[k] = 0.0 if (cp is not None and cp == str(T["tgt"][k])) else 1.0
                conf[k] = float(lp[j]) / max(int(lens[j]), 1)
                pid[k] = h64(cp if cp is not None else "INVALID:" + pred)
        model.train()
        return dict(err=err, bin=err.astype(np.uint8), conf=conf, pid=pid)


DOMAINS = {"chess": ChessDomain(), "hydro": EnvDomain("hydro"), "air": EnvDomain("air"), "chem": ChemDomain()}


def subset_idx(dom, DS, size):
    if hasattr(dom, "subset"):
        return dom.subset(DS, size)
    return np.where(np.asarray(DS.pool["rank"]) < int(size))[0]


def train_counts(DS, idx, test):
    """Witness counts (n_test, 3) of each test item's pattern at G1..G3, in the training subset idx."""
    tp = np.asarray(DS.pool["pat"])[np.sort(idx)]
    q = np.asarray(DS.tests[test]["pat"]) if isinstance(test, str) else np.asarray(test)
    return np.stack([witness_counts(tp[:, k], q[:, k]) for k in range(3)], 1)
