# ======================================================================================================
# THE WORK PLAN AND THE RUNNER. Everything the notebook does is a named "unit" with dependencies:
#   data -> smoke -> training grid -> analysis -> deletion -> curation -> larger models.
# A unit is done when results/<unit>.json exists in the bucket. Failed units leave results/<unit>.error.json with
# the traceback and a diagnosis. Several machines can run this same notebook: each claims a unit before running it.
# ======================================================================================================
CUR_TEST = {"chess": "test_rand", "hydro": "test_pub", "air": "test_station", "chem": "test"}
DEL_TEST = {"chess": "test_human", "hydro": "test_id", "air": "test_id", "chem": "test"}


class GateFailed(RuntimeError):
    """A technical check of the smoke stage failed. Not retried: the same data give the same answer."""


def size_tag(size):
    return f"n{size:g}" if isinstance(size, float) else f"n{int(size)}"


def systems_in_order(cfg):
    out = []
    for item in cfg["system_order"]:
        dom, s = item.split("/")
        if dom in cfg["domains"] and (dom != "chess" or s in cfg["chess"]["systems"]):
            out.append((dom, s))
    return out


def planned_sizes(cfg, dom, s):
    c = cfg[dom]
    return list(c.get("sizes_by_system", {}).get(s, c["sizes"]))


def model_keys(cfg, dom, s):
    return ["S"] + (["M"] if s in cfg[dom].get("m_systems", []) else [])


def grid_name(dom, s, mk, size, seed):
    return f"train/{dom}/{s}/{mk}/{size_tag(size)}/s{seed}"


def plan_units(cfg):
    """Every unit of the study, in priority order. A machine always takes the first unit whose
    dependencies are done and that no other machine holds."""
    U = []

    def add(name, kind, dom, s, deps, **args):
        U.append(SimpleNamespace(name=name, kind=kind, dom=dom, sys=s, deps=list(deps), args=args))

    systems = systems_in_order(cfg)
    for dom, s in systems:
        add(f"data/{dom}/{s}", "data", dom, s, [])
    for dom, s in systems:
        add(f"smoke/{dom}/{s}", "smoke", dom, s, [f"data/{dom}/{s}"])
    for dom, s in systems:  # main grid with the small model, then its analysis
        names = []
        for size in planned_sizes(cfg, dom, s):
            for seed in cfg["seeds"]["S"]:
                n = grid_name(dom, s, "S", size, seed)
                add(n, "train", dom, s, [f"smoke/{dom}/{s}"], mode="grid", mk="S", size=size, seed=seed)
                names.append(n)
        add(f"analysis/{dom}/{s}/S", "analysis", dom, s, names, stage="S")
    if cfg.get("candidates", {}).get("enabled"):   # round 2: candidate mechanisms, right after each system's analysis
        for dom, s in systems:
            add(f"cand/{dom}/{s}", "cand", dom, s, [f"analysis/{dom}/{s}/S"])
    if cfg.get("closure", {}).get("enabled"):      # the method: closure learner vs the transformer world model
        for dom, s in systems:
            if dom == "chess":
                add(f"closure/{dom}/{s}", "closure", dom, s, [f"analysis/{dom}/{s}/S"])
    if cfg["deletion"]["enabled"]:
        for dom, s in systems:
            names = []
            vs = cfg[dom]["verdict_size"]
            for level in cfg["deletion"]["levels"]:
                for seed in cfg["deletion"]["seeds"]:
                    n = f"delete/{dom}/{s}/{level}/s{seed}"
                    add(n, "train", dom, s, [f"smoke/{dom}/{s}"], mode="delete", mk="S", size=vs, seed=seed, level=level)
                    names.append(n)
            base = [grid_name(dom, s, "S", vs, seed) for seed in cfg["deletion"]["seeds"]]
            add(f"deletion_analysis/{dom}/{s}", "deletion_analysis", dom, s, names + base)
    if cfg["curation"]["enabled"]:
        for dom, s in systems:
            names = []
            for budget in cfg["curation"]["budgets"][dom]:
                for method in cfg["curation"]["methods"]:
                    for seed in cfg["curation"]["seeds"]:
                        n = f"curate/{dom}/{s}/{method}/b{budget}/s{seed}"
                        add(n, "train", dom, s, [f"smoke/{dom}/{s}"], mode="curate", mk="S", size=None, seed=seed,
                            method=method, budget=budget)
                        names.append(n)
            add(f"curation_analysis/{dom}/{s}", "curation_analysis", dom, s, names)
    for dom, s in systems:  # the larger model, last
        if "M" not in model_keys(cfg, dom, s):
            continue
        names = []
        for size in planned_sizes(cfg, dom, s):
            for seed in cfg["seeds"]["M"]:
                n = grid_name(dom, s, "M", size, seed)
                add(n, "train", dom, s, [f"smoke/{dom}/{s}"], mode="grid", mk="M", size=size, seed=seed)
                names.append(n)
        s_names = [grid_name(dom, s, "S", size, seed) for size in planned_sizes(cfg, dom, s) for seed in cfg["seeds"]["S"]]
        add(f"analysis/{dom}/{s}/SM", "analysis", dom, s, names + s_names, stage="SM")
    return U


# ------------------------------------------------------------------------------------------------- context
def _code_hash():
    try:
        with open(__file__, "rb") as f:
            return hashlib.blake2b(f.read(), digest_size=6).hexdigest()
    except OSError:
        return "unknown"


def make_ctx(work, cfg, store, host, deadline, workers):
    ctx = SimpleNamespace(work=work, cfg=cfg, store=store, host=host, deadline=deadline, workers=workers,
                          log_every=500, _ds=None, _ds_key=None, code=_code_hash(),
                          session=f"{host}-{int(time.time())}")
    ctx.claims = Claims(store, host, stale_min=cfg["claim_stale_min"])
    return ctx


def ensure_data(ctx, dom, s):
    rel = DOMAINS[dom].data_rel(s)
    marker = os.path.join(ctx.work, *rel.split("/"), "_DONE.json")
    if os.path.exists(marker):
        return "local"
    if ctx.store.get(f"{rel}/_DONE.json"):
        n = ctx.store.get_tree(rel + "/")
        log(f"  pulled {n} data files of {dom}/{s} from the bucket")
        return f"pulled {n} files from the bucket"
    raise RuntimeError(f"data for {dom}/{s} are neither on this machine nor in the bucket")


def get_ds(ctx, dom, s):
    if ctx._ds_key != (dom, s):
        ctx._ds, ctx._ds_key = None, None
        gpu_free()
        trim_ram()
        ensure_data(ctx, dom, s)
        t0 = time.time()
        ctx._ds = DOMAINS[dom].load(ctx, s)
        ctx._ds_key = (dom, s)
        log(f"  loaded {dom}/{s} in {time.time() - t0:.0f} s (RSS {rss_gb():.1f} GB): pool {len(ctx._ds.pool['block']):,} items "
            f"in {ctx._ds.n_blocks:,} blocks; tests " + ", ".join(f"{t} {len(d['block']):,}" for t, d in ctx._ds.tests.items()))
    return ctx._ds


def eval_rel(name):
    return f"evals/{name}.npz"


def save_eval(ctx, name, evals):
    rel = eval_rel(name)
    path = ctx.store._lpath(rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrs = {f"{t}__{k}": np.asarray(v) for t, ev in evals.items() for k, v in ev.items()}
    np.savez(path + ".tmp.npz", **arrs)
    os.replace(path + ".tmp.npz", path)
    if not ctx.store.put(rel):
        raise RuntimeError(f"upload of {rel} failed")


def load_eval(ctx, name):
    rel = eval_rel(name)
    if not ctx.store.get(rel):
        raise FileNotFoundError(f"{rel} is missing (unit {name} has no saved evaluation)")
    out = {}
    with np.load(ctx.store._lpath(rel)) as z:
        for key in z.files:
            t, k = key.split("__")
            out.setdefault(t, {})[k] = z[key]
    return out


def unit_result(ctx, name):
    r = ctx.store.read_json(f"results/{name}.json")
    return (r or {}).get("result")


# ------------------------------------------------------------------------------------------------- data unit
def u_data(ctx, u):
    dom = DOMAINS[u.dom]
    rel = dom.data_rel(u.sys)
    root = os.path.join(ctx.work, *rel.split("/"))
    marker = os.path.join(root, "_DONE.json")
    source = "built here"
    if not os.path.exists(marker) and ctx.store.get(f"{rel}/_DONE.json"):
        ctx.store.get_tree(rel + "/")
        source = "pulled from the bucket"
    if os.path.exists(marker):
        summary = jload(marker, {})
        source = source if source != "built here" else "already on this machine"
    else:
        need = ctx.cfg["disk_need_gb"][u.dom]
        free = disk_free_gb(ctx.work)
        if free < need:
            raise RuntimeError(f"only {free:.0f} GB of disk free, {u.dom} needs about {need} GB while it is built")
        t0 = time.time()
        summary = dom.prepare(ctx, u.sys)
        summary = dict(summary or {}, build_seconds=time.time() - t0, disk_gb=dir_size_gb(root))
        jdump(summary, marker)
    n_up = 0
    if ctx.cfg["share_data_via_bucket"] and source == "built here":
        n_up = ctx.store.put_tree(rel)
        if not ctx.store.put(f"{rel}/_DONE.json"):
            raise RuntimeError("data were built but the completion marker could not be uploaded")
    return dict(source=source, summary=summary, uploaded_files=n_up, disk_gb=dir_size_gb(root),
                disk_free_gb=disk_free_gb(ctx.work))


# ------------------------------------------------------------------------------------------------- smoke unit
def _ds_small_tests(DS, n, seed=3):
    D2 = SimpleNamespace(**vars(DS))
    D2.tests = {}
    for t, d in DS.tests.items():
        m = len(d["block"])
        k = min(n, m)
        sel = np.sort(np.random.default_rng(seed).choice(m, k, replace=False))
        D2.tests[t] = {kk: (np.asarray(v)[sel] if (isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == m) else v)
                       for kk, v in d.items()}
    return D2


def _all_train_units_of(cfg, dom, s):
    return [u for u in plan_units(cfg) if u.kind == "train" and u.dom == dom and u.sys == s]


def u_smoke(ctx, u):
    """Technical gates on real data, measured speeds, and the projected hours of every unit of this system."""
    c = ctx.cfg
    dom = DOMAINS[u.dom]
    gates = []

    def gate(name, ok, detail=""):
        gates.append(dict(name=name, ok=bool(ok), detail=detail))
        log(f"    gate {'ok  ' if ok else 'FAIL'} {name}: {detail}")

    t0 = time.time()
    DS = get_ds(ctx, u.dom, u.sys)
    t_load = time.time() - t0
    P = DS.pool
    n_pool = len(P["block"])
    gate("training pool is not empty", n_pool > 0, f"{n_pool:,} items, {DS.n_blocks:,} blocks")
    for t, d in DS.tests.items():
        gate(f"test set {t} is not empty", len(d["block"]) > 0, f"{len(d['block']):,} items")
    gate("selection set is not empty", len(DS.sel["block"]) > 0, f"{len(DS.sel['block']):,} items")
    pat = np.asarray(P["pat"][: min(n_pool, 200_000)])
    gate("patterns are int64 with 3 levels", pat.dtype == np.int64 and pat.ndim == 2 and pat.shape[1] == 3, f"{pat.dtype} {pat.shape}")
    distinct = [int(len(np.unique(pat[:, k]))) for k in range(3)]
    gate("ladder gets coarser (distinct G1 >= G2 >= G3)", distinct[0] >= distinct[1] >= distinct[2], f"distinct in sample {distinct}")
    for t, d in DS.tests.items():
        cm = np.asarray(d["ctrlm"])
        gate(f"controls of {t} are finite", np.isfinite(cm).all(), f"shape {cm.shape}")
    # nesting: a G1 witness implies G2 and G3 witnesses (the levels are coarsenings of each other)
    big = planned_sizes(c, u.dom, u.sys)[-1]
    idx_big = subset_idx(dom, DS, big)
    cnt = train_counts(DS, idx_big, DS.id_test)
    has1 = cnt[:, 0] > 0
    nest = float(((cnt[has1, 1] > 0) & (cnt[has1, 2] > 0)).mean()) if has1.any() else 1.0
    gate("granularity levels are nested (>= 99%)", nest >= 0.99, f"{100 * nest:.2f}% of items with a G1 witness also have G2 and G3 witnesses")
    cnt_o = train_counts(DS, idx_big, DS.primary_ood)
    share = {t: {LEVELS[k]: float((cc[:, k] > 0).mean()) for k in range(3)}
             for t, cc in ((DS.id_test, cnt), (DS.primary_ood, cnt_o))}
    log(f"    note: share of test items with a witness at the largest size: {share}")
    # speeds of every model used for this system
    small = planned_sizes(c, u.dom, u.sys)[0]
    idx_small = subset_idx(dom, DS, small)
    D2 = _ds_small_tests(DS, c["smoke"]["eval_items"][u.dom])
    sps, ips, losses, evals, vram = {}, {}, {}, {}, {}
    for mk in model_keys(c, u.dom, u.sys):
        ctx.log_every = 25
        steps = c["smoke"]["steps"][mk]
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            model, info = dom.train(ctx, DS, idx_small, mk, 0, steps, f"smoke {u.dom}/{u.sys}/{mk}", (None, None))
        finally:
            ctx.log_every = 500
        curve = [v for _, v in info["loss_curve"]]
        sps[mk] = float(info["steps_per_s_warm"])
        losses[mk] = curve
        gate(f"{mk}: training loss falls", len(curve) >= 2 and curve[-1] < 0.9 * curve[0],
             f"loss {curve[0]:.4f} -> {curve[-1]:.4f} over {steps} steps" if curve else "no loss recorded")
        ips[mk] = {}
        for t in DS.tests:
            t1 = time.time()
            ev = dom.evaluate(ctx, D2, model, t)
            dt = time.time() - t1
            n = len(D2.tests[t]["block"])
            ips[mk][t] = n / max(dt, 1e-9)
            ok = all(len(v) == n for v in ev.values()) and all(np.isfinite(np.asarray(v, float)).all() for v in ev.values())
            gate(f"{mk}: evaluation on {t} returns finite per-item arrays", ok, f"{n} items in {dt:.1f} s, mean error {float(np.mean(ev['err'])):.3f}")
            evals[(mk, t)] = ev
        vram[mk] = vram_gb()
        del model
        gpu_free()
    # dry run of every analysis on the smoke outputs (catches shape and type errors before hours of training)
    ev = evals[("S", DS.primary_ood)]
    T = D2.tests[DS.primary_ood]
    cnt_s = train_counts(DS, idx_small, T["pat"])
    y = ev["bin"].astype(float) if DS.binary else np.log(ev["err"] + 0.01)
    for name, fn in (
        ("witness regression (H2) runs", lambda: witness_glm(y, cnt_s, T["ctrlm"], T["block"], DS.binary, n_boot=3, max_n=20_000)),
        ("coverage test (H1) runs", lambda: coverage_test(_pool_blocks(DS, 400, 0)[0], np.asarray(T["pat"][:, 0]), n_orders=2)),
        ("error detection (H9) runs", lambda: auroc_compare({"witness": -np.log1p(cnt_s[:, 0]), "conf": -ev["conf"]}, ev["bin"], T["block"], n_boot=5)),
        ("curation (H7) runs", lambda: curation_select(ctx, DS, u.dom, "greedy", 5, 0, cand_cap=2_000)),
    ):
        try:
            fn()
            gate(name, True, "ok")
        except Exception as e:  # noqa: BLE001
            gate(name, False, f"{type(e).__name__}: {e}")
    # projection of every training unit of this system from the measured speeds
    rows = []
    mean_block = n_pool / max(DS.n_blocks, 1)
    for tu in _all_train_units_of(c, u.dom, u.sys):
        a = tu.args
        if a["mode"] == "curate":
            n_items = int(a["budget"] * mean_block)
        else:
            n_items = int(len(subset_idx(dom, DS, a["size"])))
        steps = dom.steps_for(ctx, n_items, a["mk"])
        t_train = steps / max(sps[a["mk"]], 1e-9)
        t_eval = sum(len(d["block"]) / max(ips[a["mk"]][t], 1e-9) for t, d in DS.tests.items())
        rows.append(dict(unit=tu.name, mode=a["mode"], mk=a["mk"], items=n_items, steps=steps,
                         hours=(t_train + t_eval) / 3600))
    by_mode = {}
    for r in rows:
        by_mode[r["mode"] + "/" + r["mk"]] = by_mode.get(r["mode"] + "/" + r["mk"], 0.0) + r["hours"]
    data_res = unit_result(ctx, f"data/{u.dom}/{u.sys}") or {}
    data_h = float((data_res.get("summary") or {}).get("build_seconds", 0.0)) / 3600
    out = dict(gates=gates, all_ok=all(g["ok"] for g in gates), load_seconds=t_load, steps_per_s=sps,
               eval_items_per_s=ips, smoke_loss=losses, vram_gb=vram, rss_gb=rss_gb(),
               witness_share_largest_size=share, distinct_patterns_sample=distinct,
               projection=dict(units=rows, hours_by_mode=by_mode, hours_training_total=float(sum(r["hours"] for r in rows)),
                               hours_data_build=data_h))
    jdump(out, ctx.store._lpath(f"results/smoke/{u.dom}/{u.sys}.partial.json"))
    if not out["all_ok"]:
        bad = [g for g in gates if not g["ok"]]
        raise GateFailed("; ".join(f"{g['name']} ({g['detail']})" for g in bad))
    return out


# ------------------------------------------------------------------------------------------------- deletion plan
def deletion_plan(ctx, DS, dom_name, level):
    """Pre-registered, deterministic choice of the patterns to delete (targets) and matched controls.
    Eligible: enough test items, at least min_train training witnesses, and at most max_train_frac of training items.
    Controls: for each target, the eligible pattern with the nearest log training count (not deleted)."""
    cd = ctx.cfg["deletion"]
    k = LEVELS.index(level)
    size = ctx.cfg[dom_name]["verdict_size"]
    idx = np.sort(subset_idx(DOMAINS[dom_name], DS, size))
    test = DEL_TEST[dom_name]
    tp = np.asarray(DS.tests[test]["pat"][:, k])
    ut, tc = np.unique(tp, return_counts=True)
    trc = witness_counts(np.asarray(DS.pool["pat"][idx, k]), ut)
    ok = (tc >= cd["min_test_items"][dom_name]) & (trc >= cd["min_train_items"]) & (trc <= cd["max_train_frac"] * len(idx))
    elig = np.where(ok)[0]
    rng = np.random.default_rng(cd["seed"] + k)
    n_t = min(cd["n_targets"], len(elig) // 2)
    tsel = np.sort(rng.choice(elig, n_t, replace=False)) if n_t else np.zeros(0, int)
    rest = list(np.setdiff1d(elig, tsel))
    csel = []
    for i in tsel:
        if not rest:
            break
        j = int(np.argmin([abs(np.log(trc[r]) - np.log(trc[i])) + 0.1 * abs(np.log(tc[r]) - np.log(tc[i])) for r in rest]))
        csel.append(rest.pop(j))
    csel = np.array(csel, int)
    return dict(level=level, size=size, test=test, n_train_items=int(len(idx)), n_eligible=int(len(elig)),
                shortfall=int(cd["n_targets"] - n_t),
                targets=[int(x) for x in ut[tsel]], controls=[int(x) for x in ut[csel]],
                target_train=[int(x) for x in trc[tsel]], target_test=[int(x) for x in tc[tsel]],
                control_train=[int(x) for x in trc[csel]], control_test=[int(x) for x in tc[csel]])


# ------------------------------------------------------------------------------------------------- curation
def _curation_sets(ctx, DS, dom_name, cand_cap=None):
    """Candidate blocks of the pool, their item indices, and the set of selection-set patterns each block covers.
    Objective (pre-registered): mass of the selection distribution covered, levels weighted equally."""
    cc = ctx.cfg["curation"]
    key = (dom_name, DS.system, cand_cap)
    if getattr(DS, "_cur_key", None) == key:
        return DS._cur
    cand = np.sort(subset_idx(DOMAINS[dom_name], DS, cc["candidate_size"][dom_name]))
    if cand_cap:
        cand = cand[:cand_cap]
    rank = np.asarray(DS.pool["rank"])[cand]
    order = np.argsort(rank, kind="stable")
    cand, rank = cand[order], rank[order]
    ub, start, nitems = np.unique(rank, return_index=True, return_counts=True)
    members = np.split(cand, start[1:])
    Pc = np.asarray(DS.pool["pat"][cand])
    S = np.asarray(DS.sel["pat"])
    lv = [LEVELS.index(L) for L in cc["levels"]]
    nu, offs, off = [], [], 0
    keys = []
    for j, k in enumerate(lv):
        u, cnt = np.unique(S[:, k], return_counts=True)
        nu.append(cnt / cnt.sum() / len(lv))
        i = np.searchsorted(u, Pc[:, k])
        i[i >= len(u)] = 0
        hit = u[i] == Pc[:, k]
        pos = np.repeat(np.arange(len(ub)), nitems)
        keys.append(pos[hit].astype(np.int64) * 10 ** 7 + off + i[hit])
        offs.append(off)
        off += len(u)
    nu = np.concatenate(nu)
    kk = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    bpos, pid = kk // 10 ** 7, kk % 10 ** 7
    cut = np.searchsorted(bpos, np.arange(len(ub) + 1))
    sets = [pid[cut[b]:cut[b + 1]] for b in range(len(ub))]
    level_of = np.concatenate([np.full(len(nu_k), j) for j, nu_k in enumerate(np.split(nu, offs[1:]))]) if len(nu) else np.zeros(0, int)
    G = SimpleNamespace(members=members, nitems=nitems, sets=sets, nu=nu, level_of=level_of, levels=[LEVELS[k] for k in lv],
                        n_blocks=len(ub))
    DS._cur_key, DS._cur = key, G
    return G


def _cov_by_level(G, blocks):
    cov = np.zeros(len(G.nu), bool)
    for b in blocks:
        cov[G.sets[b]] = True
    return {L: float(G.nu[(G.level_of == j) & cov].sum() * len(G.levels)) for j, L in enumerate(G.levels)}


def curation_select(ctx, DS, dom_name, method, budget, seed, cand_cap=None):
    G = _curation_sets(ctx, DS, dom_name, cand_cap)
    budget = min(int(budget), G.n_blocks)
    greedy, obj = greedy_curation(G.sets, G.nu, budget, seed=0)
    if method == "greedy":
        blocks = list(greedy)
    elif method == "random":  # random blocks until the same number of training items as the greedy choice
        target = int(G.nitems[greedy].sum())
        perm = np.random.default_rng(10_000 + seed).permutation(G.n_blocks)
        cum = np.cumsum(G.nitems[perm])
        blocks = list(perm[: int(np.searchsorted(cum, target)) + 1])
    else:
        raise ValueError(f"unknown curation method {method}")
    idx = np.concatenate([G.members[b] for b in blocks]) if blocks else np.zeros(0, np.int64)
    info = dict(method=method, budget=budget, n_blocks=len(blocks), n_items=int(len(idx)),
                greedy_items=int(G.nitems[greedy].sum()), coverage=_cov_by_level(G, blocks),
                coverage_greedy=_cov_by_level(G, greedy), coverage_objective=float(obj[-1]) if obj else 0.0,
                candidate_blocks=int(G.n_blocks), levels=G.levels)
    return idx, info


# ------------------------------------------------------------------------------------------------- training unit
def u_train(ctx, u):
    a = u.args
    dom = DOMAINS[u.dom]
    DS = get_ds(ctx, u.dom, u.sys)
    sel_info = {}
    if a["mode"] == "grid":
        idx = subset_idx(dom, DS, a["size"])
    elif a["mode"] == "delete":
        plan = deletion_plan(ctx, DS, u.dom, a["level"])
        idx = np.sort(subset_idx(dom, DS, a["size"]))
        k = LEVELS.index(a["level"])
        drop = np.isin(np.asarray(DS.pool["pat"][idx, k]), np.array(plan["targets"], np.int64))
        idx = idx[~drop]
        leak = int(np.isin(np.asarray(DS.pool["pat"][idx, k]), np.array(plan["targets"], np.int64)).sum())
        if leak:
            raise RuntimeError(f"deletion leak: {leak} items of target patterns are still in training")
        sel_info = dict(deleted_items=int(drop.sum()), deleted_frac=float(drop.mean()), n_targets=len(plan["targets"]),
                        leak_check_remaining=leak, plan=plan)
    elif a["mode"] == "curate":
        idx, sel_info = curation_select(ctx, DS, u.dom, a["method"], a["budget"], a["seed"])
    else:
        raise ValueError(a["mode"])
    idx = np.asarray(idx)
    if len(idx) == 0:
        raise RuntimeError("the training subset is empty")
    n_blocks_used = int(len(np.unique(np.asarray(DS.pool["rank"])[idx])))
    steps = dom.steps_for(ctx, len(idx), a["mk"])
    ck_rel = f"ckpt/{u.name}.pt"
    ck_local = ctx.store._lpath(ck_rel)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model, info = dom.train(ctx, DS, idx, a["mk"], a["seed"], steps, u.name, (ck_local, ck_rel))
    if not info["finished"]:
        return dict(incomplete=True, steps_done=info["steps_done"], steps=steps)
    evals, ev_sum = {}, {}
    for t in DS.tests:
        t0 = time.time()
        ev = dom.evaluate(ctx, DS, model, t)
        evals[t] = ev
        ev_sum[t] = dict(n=int(len(ev["err"])), mean_err=float(np.mean(ev["err"])), seconds=time.time() - t0,
                         share_bin=float(np.mean(ev["bin"])))
    save_eval(ctx, u.name, evals)
    m_rel = f"models/{u.name}.pt"
    os.makedirs(os.path.dirname(ctx.store._lpath(m_rel)), exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ctx.store._lpath(m_rel))
    ctx.store.put(m_rel)
    os.remove(ctx.store._lpath(m_rel))  # weights live in the bucket; keep local disk small
    if os.path.exists(ck_local):
        os.remove(ck_local)
    ctx.store.delete(ck_rel)
    del model
    gpu_free()
    return dict(mode=a["mode"], mk=a["mk"], size=a.get("size"), seed=a["seed"], n_items=int(len(idx)),
                n_blocks=n_blocks_used, steps=steps, steps_per_s=info["steps_per_s_warm"], train_seconds=info["seconds"],
                final_loss=info["loss_curve"][-1][1] if info["loss_curve"] else None, loss_curve=info["loss_curve"],
                n_params=info["n_params"], vram_peak_gb=vram_gb(), tests=ev_sum, selection=sel_info)


# ------------------------------------------------------------------------------------------------- runner
def _exception_diagnosis(e, tb, ctx):
    msg = f"{type(e).__name__}: {e}"
    low = (msg + tb[-2000:]).lower()
    rules = [
        ("cuda out of memory" in low or "outofmemoryerror" in low,
         "GPU memory ran out.", "Lower the batch size of this domain in CFG (train.batch), or the eval batch; the other units continue."),
        ("ram guard" in low or "memoryerror" in low or "cannot allocate memory" in low,
         "System RAM would have passed the 26 GB guard.", "Lower max_test_items or the size grid of this domain; check the RSS numbers in the record."),
        ("no space left" in low or "of disk free" in low,
         "Disk is full.", "Delete local downloads (WORK/downloads) or run on a fresh machine; finished results are in the bucket."),
        (any(s in low for s in ("urlopen", "http error", "connection", "timed out", "temporary failure", "name or service")),
         "A download failed (network or server).", "Run the notebook again: downloads resume and the unit is retried."),
        ("only" in low and "games found" in low,
         "Lichess returned too few games for this variant.", "Check the monthly list in the log; lower chess.n_games for this system."),
        ("floatingpointerror" in low or "loss became" in low,
         "Training diverged (loss not finite).", "Lower the learning rate of this model in CFG; the error record holds the step."),
        ("gatefailed" in low,
         "A technical check of the smoke stage failed on real data.", "Read the failed gate below: it names the array or measurement that is wrong."),
        ("deletion leak" in low,
         "Items of a deleted pattern were still in training.", "A pattern-hashing bug; check that patterns are int64 in the pool."),
        ("is missing" in low and "evals/" in low,
         "An evaluation file another unit should have written is not in the bucket.", "Check that unit's record; delete its result json to rerun it."),
        ("huggingface" in low or "bucket" in low,
         "The Hugging Face bucket refused a call.", "Check the token has write access to the bucket and that huggingface_hub >= 1.5 is installed."),
    ]
    hits = [dict(meaning=m, next_step=n) for cond, m, n in rules if cond]
    return dict(message=msg, likely=hits or [dict(meaning="No known pattern; read the traceback.", next_step="See the last frames below.")],
                rss_gb=rss_gb(), vram_peak_gb=vram_gb(), disk_free_gb=disk_free_gb(ctx.work))


UNIT_FUNCS = {}  # filled after the analysis module defines its units


def run_unit(ctx, u, attempt):
    log(f"=== unit {u.name} (attempt {attempt}) on {ctx.host}")
    t0 = time.time()
    status = "ok"
    try:
        out = UNIT_FUNCS[u.kind](ctx, u)
        if isinstance(out, dict) and out.get("incomplete"):
            log(f"  {u.name}: paused at the session deadline ({out.get('steps_done')}/{out.get('steps')} steps); resumes next session")
            return "paused"
        rec = dict(unit=u.name, kind=u.kind, status="ok", host=ctx.host, attempt=attempt, seconds=time.time() - t0,
                   finished_at=time.strftime("%Y-%m-%d %H:%M:%S"), rss_gb_end=rss_gb(), result=out,
                   analysis_version=ANALYSIS_VERSION)
        if not ctx.store.write_json(f"results/{u.name}.json", rec):
            raise RuntimeError("the result could not be uploaded to the bucket")
        if os.path.exists(ctx.store._lpath(f"results/{u.name}.error.json")):
            ctx.store.delete(f"results/{u.name}.error.json")
        log(f"  {u.name}: done in {(time.time() - t0) / 60:.1f} min")
    except Exception as e:  # noqa: BLE001
        status = "error"
        tb = traceback.format_exc()
        log(f"  {u.name}: FAILED - {type(e).__name__}: {e}")
        rec = dict(unit=u.name, kind=u.kind, status="error", host=ctx.host, attempt=attempt, seconds=time.time() - t0,
                   permanent=isinstance(e, GateFailed), session=ctx.session, code=ctx.code,
                   error_type=type(e).__name__, error=str(e)[:4000],
                   traceback=tb[-12000:], diagnosis=_exception_diagnosis(e, tb, ctx),
                   failed_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        part = ctx.store._lpath(f"results/smoke/{u.dom}/{u.sys}.partial.json")
        if u.kind == "smoke" and os.path.exists(part):
            rec["smoke_measurements"] = jload(part)
        ctx.store.write_json(f"results/{u.name}.error.json", rec)
    finally:
        ctx.claims.release(u.name)
        gpu_free()
        trim_ram()
    return status


ANALYSIS_VERSION = 2   # 2: monotone logistic fitter, regressions with < 30 errors marked not estimable
ANALYSIS_KINDS = ("analysis/", "deletion_analysis/", "curation_analysis/")


def _stale_analyses(ctx, done):
    """Analysis results written by an older analysis version. They are recomputed from the stored evaluations
    (minutes each); no model is retrained."""
    if not hasattr(ctx, "_checked_analysis"):
        ctx._checked_analysis = {}
    stale = set()
    for name in done:
        if not name.startswith(ANALYSIS_KINDS):
            continue
        v = ctx._checked_analysis.get(name)
        if v is None:
            r = ctx.store.read_json(f"results/{name}.json") or {}
            v = ctx._checked_analysis[name] = int(r.get("analysis_version", 1))
        if v < ANALYSIS_VERSION:
            stale.add(name)
    return stale


def scan_state(ctx):
    files = ctx.store.list("results/")
    done = {f[len("results/"):-len(".json")] for f in files if f.endswith(".json") and not f.endswith(".error.json")}
    errs = {f[len("results/"):-len(".error.json")] for f in files if f.endswith(".error.json")}
    return done - _stale_analyses(ctx, done), errs


def run_all(ctx):
    """Takes units in priority order until the session deadline or until nothing is left that this machine can do."""
    c = ctx.cfg
    units = plan_units(c)
    ctx.store.write_json("reports/plan.json", [dict(name=u.name, kind=u.kind, deps=u.deps, args=u.args) for u in units])
    ran, idle_since = [], None
    while True:
        left_min = (ctx.deadline - time.time()) / 60
        if left_min < c["min_minutes_to_start_unit"]:
            log(f"session deadline near ({left_min:.0f} min left): stopping; the next session continues")
            break
        done, errs = scan_state(ctx)
        pick, waiting, dead = None, 0, set()   # dead = failed for good, or depends on something that did
        for u in units:
            if u.name in done:
                continue
            if any(d in dead for d in u.deps):
                dead.add(u.name)
                continue
            attempt = 1
            if u.name in errs:
                er = ctx.store.read_json(f"results/{u.name}.error.json", fresh=True) or {}
                same_code = er.get("code") == ctx.code
                if er.get("session") != ctx.session and not (er.get("permanent") and same_code):
                    attempt = 1  # a new session (or new code) retries failures from earlier sessions once more
                elif (er.get("permanent") and same_code) or er.get("attempt", 1) >= c["max_attempts"]:
                    dead.add(u.name)
                    continue
                else:
                    attempt = er.get("attempt", 1) + 1
            if any(d not in done for d in u.deps):
                waiting += 1
                continue
            h = ctx.claims.holder(u.name)
            if h and h.get("host") != ctx.host:
                waiting += 1
                continue
            if ctx.claims.try_claim(u.name, attempt):
                pick = (u, attempt)
                break
        if pick is None:
            if waiting == 0:
                log(f"nothing left to run here ({len(done)} units done; {len(dead)} failed for good or blocked by a failure)")
                break
            idle_since = idle_since or time.time()
            if time.time() - idle_since > c["idle_wait_min"] * 60:
                log(f"{waiting} units wait on work running elsewhere; stopping after {c['idle_wait_min']} min idle")
                break
            log(f"{waiting} units wait on other machines; checking again in 5 min")
            time.sleep(300)
            continue
        idle_since = None
        u, attempt = pick
        st = run_unit(ctx, u, attempt)
        ran.append((u.name, st))
        if st == "ok" and hasattr(ctx, "_checked_analysis"):
            ctx._checked_analysis[u.name] = ANALYSIS_VERSION
        if st == "paused":
            break
        if u.kind in ("analysis", "deletion_analysis", "curation_analysis", "smoke", "cand", "closure"):
            try:
                build_scoreboard(ctx)
                if u.kind in ("cand", "closure"):
                    build_candidate_board(ctx)
            except Exception as e:  # noqa: BLE001
                log(f"  (scoreboard refresh failed: {e})")
    return ran
