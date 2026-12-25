# ======================================================================================================
# ANALYSIS UNITS: every hypothesis test of one system, with a sweep over sizes, seeds, test sets and model sizes,
# and a rule-based diagnosis of every result (each rule shows the measured number and its threshold).
# ======================================================================================================
def _pool_blocks(DS, max_blocks, seed):
    """Patterns of each pool block (one list per level). At most max_blocks blocks (random, seeded)."""
    rank = np.asarray(DS.pool["rank"])
    nb = DS.n_blocks
    keep = np.arange(nb) if nb <= max_blocks else np.sort(np.random.default_rng(seed).choice(nb, max_blocks, replace=False))
    if nb <= max_blocks:
        items = np.argsort(rank, kind="stable")
    else:
        m = np.zeros(nb, bool)
        m[keep] = True
        items = np.where(m[rank])[0]
        items = items[np.argsort(rank[items], kind="stable")]
    r = rank[items]
    _, start = np.unique(r, return_index=True)
    P = np.asarray(DS.pool["pat"][items])
    return [np.split(P[:, k], start[1:]) for k in range(3)]


def _count_tables(DS, idx):
    P = np.asarray(DS.pool["pat"][np.sort(np.asarray(idx))])
    return [np.unique(P[:, k], return_counts=True) for k in range(3)]


def _lookup(tabs, q):
    out = np.zeros((len(q), 3), np.int64)
    for k, (u, c) in enumerate(tabs):
        i = np.searchsorted(u, q[:, k])
        i[i >= len(u)] = 0
        hit = u[i] == q[:, k]
        out[:, k] = np.where(hit, c[i], 0)
    return out


def _y(ev, binary):
    return ev["bin"].astype(float) if binary else np.log(ev["err"].astype(float) + 0.01)


def _check(name, measured, threshold, triggered, meaning, next_step):
    return dict(check=name, measured=measured, threshold=threshold, triggered=bool(triggered), meaning=meaning,
                next_step=next_step)


# ------------------------------------------------------------------------------------------------- diagnoses
def diagnose_h1(r):
    ch = []
    err = np.abs(np.array(r["err_game"], float))
    sd = np.array(r["diag"]["pred_bootstrap_sd"], float)
    inside = np.array([m <= r["eval_limit_blocks"] for m in r["sizes"]])
    z = float(np.max((err / np.maximum(sd, 1e-9))[inside])) if inside.any() else float("nan")
    ch.append(_check("error is within the noise of estimating q", z, "max |error|/bootstrap SD <= 2", z <= 2,
                     "The formula is as good as half of the blocks can make it; the 0.03 tolerance is tighter than the data allow.",
                     "More blocks (larger data unit) or report the bootstrap band instead of a fixed tolerance."))
    dec = r["diag"]["error_by_q_decile_at_worst"]
    tot = sum(abs(v) for v in dec.values()) or 1e-12
    unseen = abs(dec.get("unseen_in_A", 0.0)) / tot
    ch.append(_check("error comes from patterns never seen in the estimation half", unseen, "share > 0.5", unseen > 0.5,
                     "Missing mass: patterns with q=0 in half A still appear in half B, so the formula under-predicts.",
                     "Add a Good-Turing correction for unseen mass, or use more blocks for estimation."))
    low = sum(abs(v) for k, v in dec.items() if k in ("q_decile_0", "q_decile_1", "q_decile_2")) / tot
    ch.append(_check("error comes from the rarest seen patterns", low, "share > 0.5", low > 0.5,
                     "Rare patterns dominate the error; their q is estimated from very few blocks.",
                     "More estimation blocks; compare with the plug-in column to see the size of the estimation effect."))
    ch.append(_check("unbiased vs plug-in estimate", dict(unbiased=r["max_abs_err"], plugin=r.get("max_abs_err_plugin")),
                     "-", False, "How much of the error is estimation bias (plug-in minus unbiased).", "-"))
    clus = r["diag"]["within_block_clustering"]
    mv = float(np.max(np.abs(np.array(r["err_move"], float))[inside])) if inside.any() else float("nan")
    ch.append(_check("patterns cluster inside blocks (game-level vs move-level formula)", dict(clustering=clus, max_err_move=mv),
                     "clustering > 1.5 and move-level error > 2x game-level", (clus or 0) > 1.5 and mv > 2 * r["max_abs_err"],
                     "Items of one block repeat patterns; the move-level formula over-counts. This supports the block-level formula.",
                     "Nothing to fix; report both formulas."))
    ch.append(_check("enough blocks", r["n_blocks"], ">= 200", r["n_blocks"] < 200,
                     "Too few blocks to estimate q and test the formula.", "Raise the data size of this system."))
    return ch


def diagnose_h2(cell_fits, sweep_rows, alpha):
    ch = []
    f0 = cell_fits[0]
    if f0.get("skipped"):
        ch.append(_check("witness counts vary", f0.get("dropped_constant_levels"), "at least one level varies", True,
                         "Every test item has the same witness count at every level: there is nothing to regress on.",
                         "Use a test set with unseen patterns or a smaller training size."))
        return ch
    coef_sum = sum(f0["coefs"].values())
    mde = max(f0["diag"]["min_detectable_coef"].values())
    ch.append(_check("power: effect larger than the minimum detectable effect", dict(coef_sum=coef_sum, mde=mde),
                     "|sum of coefs| > largest MDE", abs(coef_sum) <= mde,
                     "Underpowered: too few items or too little variation in counts to detect an effect of this size.",
                     "Pool seeds, use a larger test set, or move the verdict cell to a smaller training size."))
    ch.append(_check("direction: more witnesses -> fewer errors", coef_sum, "< 0", coef_sum >= 0,
                     "Wrong sign: common patterns are harder here (confounding by difficulty), or controls are missing.",
                     "Read the strata table: if the sign flips within strata, a difficulty control is missing."))
    me = f0["mean_err"]
    if f0["binary"]:
        ch.append(_check("error rate away from floor and ceiling", me, "0.01 < rate < 0.99", not (0.01 < me < 0.99),
                         "Almost every item is right (or wrong); a logistic fit has little to explain.",
                         "Use a harder test set or a smaller training size for the verdict."))
    so = f0["diag"]["closure_split"]["share_outside"]
    ch.append(_check("test items outside the closure at the effective level", so, "0.01 <= share <= 0.99", not (0.01 <= so <= 0.99),
                     "Almost all items are inside (or outside) the closure, so witness counts barely vary where it matters.",
                     "Use the OOD test set or a smaller training size."))
    vif = [v for v in f0["diag"]["vif"] if v is not None and np.isfinite(v)]
    ch.append(_check("collinearity between levels", max(vif) if vif else None, "max VIF <= 10", bool(vif) and max(vif) > 10,
                     "The three levels move together; the joint test still works but per-level coefficients are unstable.",
                     "Read the single-level AIC table; it is robust to collinearity."))
    pnc = f0.get("p_no_controls")
    if pnc is not None:
        ch.append(_check("controls absorb the effect", dict(p_with=f0["p_all"], p_without=pnc), "p_without < alpha <= p_with",
                         pnc < alpha <= f0["p_all"],
                         "Without controls the counts predict errors; with controls they do not: the effect is explained by piece type, "
                         "move length, rain, etc.", "Report as a negative result; check which control absorbs it (strata table)."))
    ps = [f["p_all"] for f in cell_fits if not f.get("skipped")]
    ch.append(_check("replicates across seeds", ps, f"p < {alpha} in >= 2 seeds", sum(p < alpha for p in ps) < min(2, len(ps)),
                     "The effect appears in one seed only: it is fragile.", "Look at the sweep table across sizes."))
    other = [r for r in sweep_rows if r.get("p_all") is not None]
    if other:
        n_pass = sum((r["p_all"] < alpha) and (r.get("coef_sum", 0) < 0) for r in other)
        ch.append(_check("holds elsewhere in the sweep (sizes x tests x seeds x models)", f"{n_pass}/{len(other)}", "majority",
                         n_pass < len(other) / 2, "The effect depends on where it is measured.",
                         "Read the sweep table: which sizes or tests carry it."))
    st = f0["diag"]["strata"]
    if st:
        sp = sum(v["p"] < alpha for v in st.values())
        ch.append(_check("strata with a significant effect", f"{sp}/{len(st)}", "-", False,
                         "How widely the effect holds across piece types / clusters / reaction classes.", "-"))
    return ch


def diagnose_h9(r, degenerate):
    ch = []
    a = r["auroc"]
    w = a.get("witness")
    ch.append(_check("witness AUROC above chance", w, "> 0.55", (w or 0) <= 0.55,
                     "Witness counts do not rank errors at all on this test set.", "Check H2 for this cell; if H2 holds, errors are rare."))
    for k, d in r.get("diff_vs_witness", {}).items():
        if k in degenerate:
            continue
        ch.append(_check(f"witness beats {k}", d, "CI lower bound > 0", d["ci95"][0] <= 0,
                         f"{k} detects errors as well or better than witness counts.",
                         "Report the combined score (witness + confidence) as the practical detector."))
    if "combined_auroc" in r:
        ch.append(_check("witness adds to confidence", dict(conf=a.get("conf"), combined=r["combined_auroc"]),
                         "combined > confidence + 0.01", r["combined_auroc"] <= (a.get("conf") or 0) + 0.01,
                         "Counts carry no information beyond the model's own confidence.", "-"))
    return ch


def diagnose_h3(r):
    ch = [_check("enough cells", r["n"], ">= 6", r["n"] < 6, "Too few cells for a rank correlation.", "Wait for more systems.")]
    ch.append(_check("coverage varies across cells", r.get("coverage_range"), "range > 0.1", (r.get("coverage_range") or 0) <= 0.1,
                     "All cells have nearly the same coverage; rank correlation is noise.", "Include the OOD test sets."))
    ch.append(_check("holds within a data size (partial)", r.get("rho_within_size"), ">= 0.5", (r.get("rho_within_size") or 0) < 0.5,
                     "The correlation is carried by data size alone (more data -> more coverage and less error).",
                     "Report the within-size correlation as the stricter test."))
    return ch


def diagnose_h2b(arm, pass_mark):
    ch = []
    ch.append(_check("enough eligible patterns", dict(targets=len(arm["plan"]["targets"]), shortfall=arm["plan"]["shortfall"]),
                     "20 targets", arm["plan"]["shortfall"] > 0, "Fewer patterns met the eligibility rule than planned.",
                     "Lower min_test_items for this domain."))
    b = arm["before_target"]
    ch.append(_check("ceiling: targets already wrong before deletion", b, "< 0.8 (binary)", arm["binary"] and b >= 0.8,
                     "Error on target items is near 1 before deletion, so it cannot rise.", "Choose targets with lower baseline error."))
    ch.append(_check("training noise (control patterns move)", arm["control_ratio"], "0.8 .. 1.25",
                     not (0.8 <= arm["control_ratio"] <= 1.25),
                     "Errors on patterns that were NOT deleted changed a lot: seed-to-seed noise is large.", "Add seeds."))
    ch.append(_check("coarser witnesses remain after deletion", arm["coarser_witness_median"], "-", arm["level"] == "G1"
                     and arm["coarser_witness_median"].get("G2", 0) > 0 and arm["est"] < pass_mark,
                     "The model still sees the same move/regime at the coarser level; if the effective level is G2, "
                     "deleting G1 should not hurt (that is H2c, not a failure of the theory).", "Compare with the G2 arm."))
    ch.append(_check("side effects on other items", arm["other_ratio"], "0.9 .. 1.1", not (0.9 <= arm["other_ratio"] <= 1.1),
                     "Deleting the targets changed errors everywhere (less data overall).", "The DiD against controls corrects this."))
    return ch


def diagnose_h7(b):
    ch = []
    gain = {L: b["cov_greedy"][L] - b["cov_random"][L] for L in b["cov_greedy"]}
    ch.append(_check("greedy covers more of the target distribution", gain, "gain > 0.02 at some level",
                     max(gain.values()) <= 0.02, "The objective does not separate greedy from random at this budget.",
                     "Use a smaller budget or a finer level."))
    ch.append(_check("coverage gain turns into lower error", dict(effect=b["est"], cov_gain=max(gain.values())),
                     "effect > 0 when coverage gain > 0.02", max(gain.values()) > 0.02 and b["est"] <= 0,
                     "More coverage did not help: the covered patterns are not what limits the model here.",
                     "Check the effective level (H2c) and curate at that level."))
    ch.append(_check("effect larger than seed noise", dict(effect=b["est"], seed_sd=b["seed_sd"]), "|effect| > 2 x seed SD",
                     abs(b["est"]) <= 2 * b["seed_sd"], "Seed-to-seed spread is as large as the effect.", "Add seeds."))
    ch.append(_check("equal training size", dict(greedy=b["items_greedy"], random=b["items_random"]), "within 5%",
                     abs(b["items_greedy"] - b["items_random"]) > 0.05 * max(b["items_greedy"], 1),
                     "The two arms did not get the same number of items.", "Check the random arm's block draw."))
    return ch


def checks_md(ch):
    rows = sorted(ch, key=lambda c: not c["triggered"])
    return md_table([dict(flag="**YES**" if c["triggered"] else "no", check=c["check"], measured=_short(c["measured"]),
                          threshold=c["threshold"], meaning=c["meaning"], next=c["next_step"]) for c in rows],
                    ["flag", "check", "measured", "threshold", "meaning", "next"])


def _short(v):
    if isinstance(v, dict):
        return "; ".join(f"{k}={_fmt(x) if not isinstance(x, dict) else _short(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return _fmt([float(x) if isinstance(x, (int, float, np.floating)) else x for x in v][:12])
    return _fmt(v)


# ------------------------------------------------------------------------------------------------- analysis unit
def u_analysis(ctx, u):
    c = ctx.cfg
    A = c["analysis"]
    dom, s = u.dom, u.sys
    D = DOMAINS[dom]
    DS = get_ds(ctx, dom, s)
    mks = ["S"] + (["M"] if u.args["stage"] == "SM" else [])
    sizes = planned_sizes(c, dom, s)
    vsize = c[dom]["verdict_size"]
    alpha = A["alpha"]
    tests = list(DS.tests)
    log(f"  analysis {dom}/{s}/{u.args['stage']}: loading evaluations")
    EV = {}
    for mk in mks:
        for size in sizes:
            for seed in c["seeds"][mk]:
                EV[(mk, size, seed)] = load_eval(ctx, grid_name(dom, s, mk, size, seed))
    tabs = {size: _count_tables(DS, subset_idx(D, DS, size)) for size in sizes}
    counts = {(size, t): _lookup(tabs[size], np.asarray(DS.tests[t]["pat"])) for size in sizes for t in tests}
    out = dict(domain=dom, system=s, stage=u.args["stage"], tests=tests, sizes=sizes, verdict_size=vsize,
               primary_test=DS.primary_ood, binary=DS.binary)
    # ---------------- H1: coverage formula, every test set and level
    log("  H1 coverage")
    blocks = _pool_blocks(DS, A["h1_max_blocks"], 0)
    h1 = {}
    for t in tests:
        tp = np.asarray(DS.tests[t]["pat"])
        for k, L in enumerate(LEVELS):
            r = coverage_test(blocks[k], tp[:, k], n_orders=A["h1_orders"], seed=k, tol=A["h1_tol"])
            r["checks"] = diagnose_h1(r)
            h1[f"{t}/{L}"] = r
    h1t = {}  # secondary: estimate on the earlier half of the blocks, predict the later half (drift)
    tp = np.asarray(DS.tests[DS.primary_ood]["pat"])
    for k, L in enumerate(LEVELS):
        r = coverage_test(blocks[k], tp[:, k], n_orders=A["h1_orders"], seed=k, tol=A["h1_tol"], split="ordered")
        h1t[f"{DS.primary_ood}/{L}"] = dict(max_abs_err=r["max_abs_err"], pass_=r["pass_"], max_abs_err_plugin=r["max_abs_err_plugin"],
                                            missing_mass=r["missing_mass_from_A"])
    out["H1_ordered_split"] = h1t
    out["H1"] = dict(pass_=all(r["pass_"] for r in h1.values()), cells=h1,
                     worst=max(h1, key=lambda key: h1[key]["max_abs_err"] if h1[key]["max_abs_err"] is not None else -1))
    # ---------------- H2 sweep: every model x size x seed x test
    log("  H2 witness regressions (sweep)")
    sweep = []
    for (mk, size, seed), ev in EV.items():
        for t in tests:
            T = DS.tests[t]
            f = witness_glm(_y(ev[t], DS.binary), counts[(size, t)], T["ctrlm"], T["block"], DS.binary,
                            n_boot=A["h2_boot_sweep"], seed=seed, max_n=A["h2_max_n"])
            sweep.append(dict(mk=mk, size=size, seed=seed, test=t, n=f["n"], mean_err=f["mean_err"], p_all=f.get("p_all"),
                              coef_sum=sum(f["coefs"].values()) if "coefs" in f else None,
                              G1=f.get("coefs", {}).get("G1"), G2=f.get("coefs", {}).get("G2"), G3=f.get("coefs", {}).get("G3"),
                              eff=f.get("effective_level"), share_outside=f.get("diag", {}).get("closure_split", {}).get("share_outside"),
                              dropped=",".join(f.get("dropped_constant_levels", [])), pr2_gain=f.get("diag", {}).get("pseudo_r2_gain"),
                              skipped=f.get("skipped", "")))
    # ---------------- H2 verdict cell (pre-registered): primary test, verdict size, small model, all seeds
    log("  H2 verdict cell")
    t = DS.primary_ood
    T = DS.tests[t]
    cell = []
    for seed in c["seeds"]["S"]:
        ev = EV[("S", vsize, seed)][t]
        f = witness_glm(_y(ev, DS.binary), counts[(vsize, t)], T["ctrlm"], T["block"], DS.binary, n_boot=A["h2_boot"],
                        seed=seed, max_n=A["h2_max_n"], strata=T["strata"], alpha=alpha)
        if not f.get("skipped"):
            f0 = witness_glm(_y(ev, DS.binary), counts[(vsize, t)], None, T["block"], DS.binary, n_boot=0, seed=seed,
                             max_n=A["h2_max_n"])
            f["p_no_controls"] = f0.get("p_all")
            if not DS.binary:  # robustness: the top-10% error label with a logistic fit
                fb = witness_glm(ev["bin"].astype(float), counts[(vsize, t)], T["ctrlm"], T["block"], True, n_boot=0,
                                 seed=seed, max_n=A["h2_max_n"])
                f["p_binary_label"] = fb.get("p_all")
        cell.append(f)
    ok_seeds = [(not f.get("skipped")) and f["p_all"] < alpha and sum(f["coefs"].values()) < 0 for f in cell]
    need = min(2, len(cell))
    h2_pass = sum(ok_seeds) >= need
    out["H2"] = dict(pass_=h2_pass, seeds_passing=int(sum(ok_seeds)), seeds=len(cell), need=need, test=t, size=vsize,
                     fits=cell, sweep=sweep, checks=diagnose_h2(cell, sweep, alpha))
    # ---------------- H2c effective level (mode over seeds)
    effs = [f.get("effective_level") for f in cell if f.get("effective_level")]
    eff = max(set(effs), key=effs.count) if effs else None
    out["H2c"] = dict(effective_level=eff, per_seed=effs, pass_=(eff in ("G1", "G2")) if dom == "chess" else None,
                      aic=[f.get("aic") for f in cell], aic_controls_only=[f.get("aic_controls_only") for f in cell],
                      drop_one_p=[f.get("drop_one_p") for f in cell])
    k_eff = LEVELS.index(eff) if eff else 0
    # ---------------- H3 cells: coverage at the effective level vs error, every model x size x test
    cells = []
    for mk in mks:
        for size in sizes:
            for t in tests:
                errs = [float(np.mean(EV[(mk, size, sd)][t]["err"])) for sd in c["seeds"][mk]]
                cov = (counts[(size, t)] > 0).mean(0)
                cells.append(dict(system=s, mk=mk, size=size, test=t, mean_err=float(np.mean(errs)), err_sd=float(np.std(errs)),
                                  coverage_eff=float(cov[k_eff]), coverage=dict(zip(LEVELS, map(float, cov)))))
    out["H3_cells"] = cells
    sp = spearman_boot([x["coverage_eff"] for x in cells], [-x["mean_err"] for x in cells])
    out["H3_system"] = sp
    # ---------------- H9 error detection at the verdict cell
    log("  H9 error detection")
    evs = [EV[("S", vsize, sd)][t] for sd in c["seeds"]["S"]]
    cnt = counts[(vsize, t)]
    label = evs[0]["bin"].astype(bool)
    scores = {"witness": -np.log1p(cnt[:, k_eff]).astype(float), "witness_all_levels": -np.log1p(cnt).sum(1).astype(float)}
    if DS.binary:
        scores["conf"] = -evs[0]["conf"].astype(float)
        pids = np.stack([e["pid"] for e in evs], 1)
        scores["ensemble"] = np.array([len(set(row)) for row in pids], float) - 1
    else:
        scores["ensemble"] = np.stack([e["pid"] for e in evs], 1).std(1).astype(float)
    degenerate = [k for k, v in scores.items() if len(np.unique(v)) < 2]
    h9 = auroc_compare(scores, label, T["block"], n_boot=A["h9_boot"])
    if "conf" in scores:  # does the witness count add to the model's confidence? fit on half, score on the other half
        rng = np.random.default_rng(0)
        half = rng.random(len(label)) < 0.5
        Xc = np.stack([scores["conf"], scores["witness"]], 1)
        Xc = (Xc - Xc[half].mean(0)) / (Xc[half].std(0) + 1e-9)
        b, _, _ = _logit_fit(np.hstack([np.ones((half.sum(), 1)), Xc[half]]), label[half].astype(float))
        h9["combined_auroc"] = auroc(np.hstack([np.ones(((~half).sum(), 1)), Xc[~half]]) @ b, label[~half])
        h9["combined_coefs"] = dict(intercept=float(b[0]), conf=float(b[1]), witness=float(b[2]))
        h9["conf_auroc_same_half"] = auroc(scores["conf"][~half], label[~half])   # like-for-like reference
    beats = [d["ci95"][0] > 0 for k, d in h9.get("diff_vs_witness", {}).items() if k not in degenerate and k != "witness_all_levels"]
    out["H9"] = dict(pass_=bool(beats) and all(beats), test=t, size=vsize, degenerate_scores=degenerate, **h9,
                     checks=diagnose_h9(h9, degenerate + ["witness_all_levels"]))
    # ---------------- write the system report
    md = system_report_md(out)
    rel = f"reports/systems/{dom}_{s}_{u.args['stage']}.md"
    atomic_write_bytes(ctx.store._lpath(rel), md.encode())
    ctx.store.put(rel)
    out["report"] = rel
    return out


def system_report_md(o):
    L = [f"# {o['domain']} / {o['system']}: hypothesis tests (stage {o['stage']})\n",
         f"Verdict cell: test **{o['primary_test']}**, training size **{o['verdict_size']}**, small model, all seeds. "
         f"Every other cell is in the sweep tables, so a failure can be traced to where it happens.\n"]
    h1 = o["H1"]
    L.append(f"\n## H1 coverage formula: {'PASS' if h1['pass_'] else 'FAIL'}\n")
    L.append("Pass mark: max |predicted - actual coverage| <= 0.03 for every m up to half the estimation blocks, at every level and test.\n\n")
    L.append(md_table([dict(cell=k, max_abs_err=r["max_abs_err"], plugin_err=r["max_abs_err_plugin"], pass_=r["pass_"], blocks=r["n_blocks"],
                            missing_mass=r["missing_mass_from_A"], clustering=r["diag"]["within_block_clustering"],
                            final_cov=r["actual"][-1] if r["actual"] else None) for k, r in h1["cells"].items()],
                      ["cell", "max_abs_err", "plugin_err", "pass_", "blocks", "missing_mass", "clustering", "final_cov"]))
    L.append("\nSecondary (not a pass mark): estimate on the earlier half of the blocks, predict the later half. "
             "A gap here measures drift between earlier and later data.\n\n"
             + md_table([dict(cell=k, **v) for k, v in o.get("H1_ordered_split", {}).items()],
                        ["cell", "max_abs_err", "max_abs_err_plugin", "missing_mass", "pass_"]))
    w = h1["cells"][h1["worst"]]
    L.append(f"\nWorst cell `{h1['worst']}`, diagnosis:\n\n" + checks_md(w["checks"]))
    L.append("\nPredicted vs actual coverage in the worst cell:\n\n" + md_table(
        [dict(m=m, actual=a, pred_game=p, pred_plugin=pp, pred_move=q, err=e) for m, a, p, pp, q, e in
         zip(w["sizes"], w["actual"], w["pred_game"], w["pred_plugin"], w["pred_move"], w["err_game"])],
        ["m", "actual", "pred_game", "pred_plugin", "pred_move", "err"]))
    h2 = o["H2"]
    L.append(f"\n## H2 witness counts predict errors after controls: {'PASS' if h2['pass_'] else 'FAIL'}\n")
    L.append(f"Pass mark: likelihood-ratio p < 0.01 with a negative total witness effect in >= {h2['need']} of {h2['seeds']} seeds. "
             f"Seeds passing: **{h2['seeds_passing']}**.\n\n")
    L.append(md_table([dict(seed=i, p=f.get("p_all"), p_no_controls=f.get("p_no_controls"), p_binary_label=f.get("p_binary_label"),
                            G1=f.get("coefs", {}).get("G1"), G2=f.get("coefs", {}).get("G2"), G3=f.get("coefs", {}).get("G3"),
                            eff=f.get("effective_level"), mean_err=f.get("mean_err"), n=f.get("n"),
                            dropped=f.get("dropped_constant_levels")) for i, f in enumerate(h2["fits"])],
                      ["seed", "p", "p_no_controls", "p_binary_label", "G1", "G2", "G3", "eff", "mean_err", "n", "dropped"]))
    L.append("\nDiagnosis:\n\n" + checks_md(h2["checks"]))
    f0 = next((f for f in h2["fits"] if not f.get("skipped")), None)
    if f0:
        L.append("\nError by witness-count bin (seed 0), the shape of the closure effect:\n\n")
        rows = []
        for lev, d in f0["diag"]["curve_by_count_bin"].items():
            for b, v in d.items():
                rows.append(dict(level=lev, count_bin=b, n=v["n"], mean_err=v["mean_err"]))
        L.append(md_table(rows, ["level", "count_bin", "n", "mean_err"]))
        if f0["diag"]["strata"]:
            L.append("\nBy stratum:\n\n" + md_table([dict(stratum=k, **{kk: vv for kk, vv in v.items() if kk != "coefs"})
                                                      for k, v in f0["diag"]["strata"].items()], ["stratum", "n", "p", "mean_err"]))
    L.append("\nFull sweep (every model, size, seed and test)"
             + ("" if o["binary"] else "; here mean_err is the mean of log(normalised error + 0.01)") + ":\n\n" + md_table(
        h2["sweep"], ["mk", "size", "seed", "test", "n", "mean_err", "p_all", "coef_sum", "G1", "G2", "G3", "eff", "share_outside", "dropped", "skipped"]))
    h2c = o["H2c"]
    L.append(f"\n## H2c effective granularity: **{h2c['effective_level']}** (per seed {h2c['per_seed']})"
             + ("" if h2c["pass_"] is None else f" - {'PASS' if h2c['pass_'] else 'FAIL'} (chess needs G1 or G2)") + "\n\n")
    L.append(md_table([dict(seed=i, **(a or {}), controls_only=c0) for i, (a, c0) in enumerate(zip(h2c["aic"], h2c["aic_controls_only"]))],
                      ["seed", "G1", "G2", "G3", "controls_only"]) + "\n(AIC of single-level fits; lower is better.)\n")
    L.append("\n## H3 cells (coverage at the effective level vs error)\n\n")
    L.append(f"Within this system: Spearman {_fmt(o['H3_system'].get('rho'))} CI {_fmt(o['H3_system'].get('ci95'))}; "
             "the pre-registered test pools all systems of the domain (scoreboard).\n\n")
    L.append(md_table(o["H3_cells"], ["mk", "size", "test", "mean_err", "err_sd", "coverage_eff"]))
    h9 = o["H9"]
    L.append(f"\n## H9 error detection: {'PASS' if h9['pass_'] else 'FAIL'}\n\n")
    L.append(md_table([dict(score=k, auroc=v, ci95=h9["ci95"].get(k)) for k, v in h9["auroc"].items()], ["score", "auroc", "ci95"]))
    if "combined_auroc" in h9:
        L.append(f"\nConfidence + witness (fit on half, scored on the other half): AUROC {_fmt(h9['combined_auroc'])}; "
                 f"confidence alone on the same half: {_fmt(h9.get('conf_auroc_same_half'))}; "
                 f"coefficients {h9.get('combined_coefs')}\n")
    L.append("\nDiagnosis:\n\n" + checks_md(h9["checks"]))
    return "".join(L)


# ------------------------------------------------------------------------------------------------- H2b deletion
def u_deletion_analysis(ctx, u):
    c = ctx.cfg
    dom, s = u.dom, u.sys
    DS = get_ds(ctx, dom, s)
    vs = c[dom]["verdict_size"]
    test = DEL_TEST[dom]
    T = DS.tests[test]
    idx = np.sort(subset_idx(DOMAINS[dom], DS, vs))
    eps = 0.01 if DS.binary else 0.0
    pass_mark = c["deletion"]["pass_ratio"][dom]
    arms = {}
    for level in c["deletion"]["levels"]:
        plan = deletion_plan(ctx, DS, dom, level)
        k = LEVELS.index(level)
        tp = np.asarray(T["pat"][:, k])
        tg, cg = np.array(plan["targets"], np.int64), np.array(plan["controls"], np.int64)
        tm, cm = np.isin(tp, tg), np.isin(tp, cg)
        B, Aft = [], []
        for seed in c["deletion"]["seeds"]:
            B.append(load_eval(ctx, grid_name(dom, s, "S", vs, seed))[test]["err"].astype(float))
            Aft.append(load_eval(ctx, f"delete/{dom}/{s}/{level}/s{seed}")[test]["err"].astype(float))
        b, a = np.mean(B, 0), np.mean(Aft, 0)

        def per_pattern(mask, pats):
            pp = tp[mask]
            return np.array([b[mask][pp == p].mean() for p in pats]), np.array([a[mask][pp == p].mean() for p in pats])

        tb, ta = per_pattern(tm, tg)
        cb, ca = per_pattern(cm, cg)

        def stat(tb, ta, cb, ca):
            rt = (ta.mean() + eps) / max(tb.mean() + eps, 1e-12)
            rc = (ca.mean() + eps) / max(cb.mean() + eps, 1e-12)
            return rt / rc, rt, rc

        est, rt, rc = stat(tb, ta, cb, ca)
        rng = np.random.default_rng(0)
        bs = []
        for _ in range(c["deletion"]["n_boot"]):
            i = rng.integers(0, len(tb), len(tb))
            j = rng.integers(0, len(cb), len(cb))
            bs.append(stat(tb[i], ta[i], cb[j], ca[j])[0])
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        other = ~(tm | cm)
        # witnesses that remain at coarser levels for target items after deletion
        Pidx = np.asarray(DS.pool["pat"][idx])
        keep = ~np.isin(Pidx[:, k], tg)
        coarse = {}
        for kk in range(k + 1, 3):
            cnt = witness_counts(Pidx[keep, kk], np.asarray(T["pat"][tm, kk]))
            coarse[LEVELS[kk]] = float(np.median(cnt)) if len(cnt) else 0.0
        arm = dict(level=level, plan=plan, binary=DS.binary, est=float(est), ci95=ci, target_ratio=float(rt), control_ratio=float(rc),
                   before_target=float(tb.mean()), after_target=float(ta.mean()), before_control=float(cb.mean()),
                   after_control=float(ca.mean()), other_ratio=float((a[other].mean() + eps) / max(b[other].mean() + eps, 1e-12)),
                   n_target_items=int(tm.sum()), n_control_items=int(cm.sum()), coarser_witness_median=coarse,
                   per_target=[dict(pattern=int(p), train_deleted=plan["target_train"][i], test_n=plan["target_test"][i],
                                    before=float(tb[i]), after=float(ta[i])) for i, p in enumerate(tg)],
                   pass_=bool(est >= pass_mark and ci[0] > 1.0))
        arm["checks"] = diagnose_h2b(arm, pass_mark)
        arms[level] = arm
    main = arms.get("G1") or next(iter(arms.values()))
    out = dict(domain=dom, system=s, test=test, size=vs, pass_mark=pass_mark, arms=arms, pass_=main["pass_"])
    L = [f"# {dom} / {s}: H2b deletion test - {'PASS' if out['pass_'] else 'FAIL'}\n\n",
         f"Delete every training item of 20 target patterns, retrain (seeds {c['deletion']['seeds']}), compare error on the target "
         f"test items with the same seeds trained on the full data. Statistic: (after/before on targets) / (after/before on matched "
         f"control patterns that were not deleted). Pass mark (G1 arm): >= {pass_mark} with the 95% CI above 1.\n"]
    for level, arm in arms.items():
        L.append(f"\n## {level} arm: ratio {_fmt(arm['est'])} CI {_fmt(arm['ci95'])} - {'PASS' if arm['pass_'] else 'below the mark'}\n\n")
        L.append(md_table([dict(what=k, value=arm[k]) for k in ("before_target", "after_target", "before_control", "after_control",
                                                                  "target_ratio", "control_ratio", "other_ratio", "n_target_items",
                                                                  "n_control_items")], ["what", "value"]))
        L.append(f"\nMedian coarser-level witnesses left for target items: {arm['coarser_witness_median']}\n\nDiagnosis:\n\n"
                 + checks_md(arm["checks"]) + "\nPer target:\n\n"
                 + md_table(arm["per_target"], ["pattern", "train_deleted", "test_n", "before", "after"]))
    rel = f"reports/systems/{dom}_{s}_deletion.md"
    atomic_write_bytes(ctx.store._lpath(rel), "".join(L).encode())
    ctx.store.put(rel)
    out["report"] = rel
    return out


# ------------------------------------------------------------------------------------------------- H7 curation
def u_curation_analysis(ctx, u):
    c = ctx.cfg
    cc = c["curation"]
    dom, s = u.dom, u.sys
    DS = get_ds(ctx, dom, s)
    test = CUR_TEST[dom]
    T = DS.tests[test]
    rows = []
    for budget in cc["budgets"][dom]:
        E, info, means = {}, {}, {}
        for method in cc["methods"]:
            errs = []
            for seed in cc["seeds"]:
                n = f"curate/{dom}/{s}/{method}/b{budget}/s{seed}"
                errs.append(load_eval(ctx, n)[test]["err"].astype(float))
                info[method] = (unit_result(ctx, n) or {}).get("selection", {})
            E[method] = np.mean(errs, 0)
            means[method] = [float(e.mean()) for e in errs]
        g, r = E["greedy"], E["random"]
        cl = np.asarray(T["block"])
        ucl, inv = np.unique(cl, return_inverse=True)
        mem = [np.where(inv == j)[0] for j in range(len(ucl))]
        rng = np.random.default_rng(0)

        def eff(gg, rr):
            return (rr.mean() - gg.mean()) * 100 if dom == "chess" else 1 - gg.mean() / max(rr.mean(), 1e-12)

        bs = []
        for _ in range(cc["n_boot"]):
            ii = np.concatenate([mem[j] for j in rng.integers(0, len(ucl), len(ucl))])
            bs.append(eff(g[ii], r[ii]))
        est = float(eff(g, r))
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        mark = cc["pass_mark"][dom]
        sd = float(np.mean([np.std(means[m]) for m in means]))
        seed_sd = sd * 100 if dom == "chess" else sd / max(r.mean(), 1e-12)
        b = dict(budget=budget, est=est, ci95=ci, unit="accuracy points" if dom == "chess" else "relative error reduction",
                 err_greedy=float(g.mean()), err_random=float(r.mean()), seed_means=means, seed_sd=seed_sd,
                 cov_greedy=info.get("greedy", {}).get("coverage", {}), cov_random=info.get("random", {}).get("coverage", {}),
                 items_greedy=info.get("greedy", {}).get("n_items", 0), items_random=info.get("random", {}).get("n_items", 0),
                 blocks_greedy=info.get("greedy", {}).get("n_blocks", 0), blocks_random=info.get("random", {}).get("n_blocks", 0),
                 pass_=bool(est >= mark and ci[0] > 0))
        b["checks"] = diagnose_h7(b) if b["cov_greedy"] and b["cov_random"] else []
        rows.append(b)
    smallest = sorted(rows, key=lambda x: x["budget"])[:2]
    out = dict(domain=dom, system=s, test=test, budgets=rows, pass_=all(x["pass_"] for x in smallest),
               pass_mark=cc["pass_mark"][dom])
    L = [f"# {dom} / {s}: H7 curation - {'PASS' if out['pass_'] else 'FAIL'}\n\n",
         f"Greedy coverage curation vs random blocks with the same number of training items, scored on {test}. "
         f"Pass mark: effect >= {cc['pass_mark'][dom]} ({rows[0]['unit']}) with the CI above 0, at the two smallest budgets.\n\n",
         md_table(rows, ["budget", "est", "ci95", "err_greedy", "err_random", "items_greedy", "items_random", "blocks_greedy",
                         "blocks_random", "seed_sd", "pass_"])]
    for b in rows:
        L.append(f"\n### Budget {b['budget']}\n\nCoverage of the target distribution: greedy {_short(b['cov_greedy'])}; "
                 f"random {_short(b['cov_random'])}\n\n" + (checks_md(b["checks"]) if b["checks"] else ""))
    rel = f"reports/systems/{dom}_{s}_curation.md"
    atomic_write_bytes(ctx.store._lpath(rel), "".join(L).encode())
    ctx.store.put(rel)
    out["report"] = rel
    return out
