# ======================================================================================================
# SCOREBOARD: every hypothesis x system, the domain-level verdicts, unit status, failures with their diagnosis,
# and the time projection measured by the smoke stage. Rebuilt from the bucket, so any machine shows all results.
# ======================================================================================================
def _mark(v):
    return "PASS" if v is True else ("FAIL" if v is False else ("-" if v is None else str(v)))


def build_scoreboard(ctx):
    c = ctx.cfg
    st = ctx.store
    files = [f for f in st.list("results/") if f.endswith(".json")]
    st.get_many([f for f in files if not f.endswith(".error.json")])        # finished results never change
    st.get_many([f for f in files if f.endswith(".error.json")], force=True)  # error records can be updated
    units = plan_units(c)
    listed = set(files)
    for u in units:  # an error record deleted in the bucket (unit later succeeded) must not linger locally
        p = st._lpath(f"results/{u.name}.error.json")
        if os.path.exists(p) and f"results/{u.name}.error.json" not in listed:
            os.remove(p)
    rec = {u.name: jload(st._lpath(f"results/{u.name}.json")) for u in units}
    err = {u.name: jload(st._lpath(f"results/{u.name}.error.json")) for u in units}
    done = {n for n, r in rec.items() if r}
    systems = systems_in_order(c)

    def res(name):
        r = rec.get(name)
        return r.get("result") if r else None

    def state(name):
        if rec.get(name):
            return "done"
        e = err.get(name)
        if e:
            return ("failed (retried in the next session)" if not e.get("permanent") else "failed (gate)") \
                if (e.get("permanent") or e.get("attempt", 1) >= c["max_attempts"]) else "error, will retry"
        return "pending"

    rows, per_dom = [], {}
    for dom, s in systems:
        an = res(f"analysis/{dom}/{s}/SM") or res(f"analysis/{dom}/{s}/S")
        de = res(f"deletion_analysis/{dom}/{s}")
        cu = res(f"curation_analysis/{dom}/{s}")
        sm = res(f"smoke/{dom}/{s}")
        row = dict(system=f"{dom}/{s}", smoke=_mark(sm["all_ok"]) if sm else state(f"smoke/{dom}/{s}"),
                   H1=_mark(an["H1"]["pass_"]) if an else state(f"analysis/{dom}/{s}/S"),
                   H2=_mark(an["H2"]["pass_"]) if an else "",
                   H2_seeds=f"{an['H2']['seeds_passing']}/{an['H2']['seeds']}" if an else "",
                   H2c=(an["H2c"]["effective_level"] or "-") + ("" if an["H2c"]["pass_"] is None else f" ({_mark(an['H2c']['pass_'])})") if an else "",
                   H9=_mark(an["H9"]["pass_"]) if an else "",
                   H2b=(_mark(de["pass_"]) + f" ({_fmt(de['arms'].get('G1', {}).get('est'))})") if de else state(f"deletion_analysis/{dom}/{s}"),
                   H7=_mark(cu["pass_"]) if cu else state(f"curation_analysis/{dom}/{s}"))
        rows.append(row)
        d = per_dom.setdefault(dom, dict(systems=0, H1=[], H2=[], H2c=[], H9=[], H2b=[], H7=[], cells=[]))
        d["systems"] += 1
        if an:
            d["H1"].append(an["H1"]["pass_"])
            d["H2"].append(an["H2"]["pass_"])
            d["H9"].append(an["H9"]["pass_"])
            if an["H2c"]["pass_"] is not None:
                d["H2c"].append(an["H2c"]["pass_"])
            d["cells"] += an["H3_cells"]
        if de:
            d["H2b"].append(de["pass_"])
        if cu:
            d["H7"].append(cu["pass_"])
    # domain-level verdicts (pre-registered: chess >= 7 of 9 systems; each science domain judged on its one system,
    # and the science side passes with >= 2 of 3 domains)
    dom_rows, h3 = [], {}
    for dom, d in per_dom.items():
        cells = d["cells"]
        h = None
        if cells:
            x = np.array([q["coverage_eff"] for q in cells])
            y = -np.array([q["mean_err"] for q in cells])
            h = spearman_boot(x, y)
            sz = np.array([str(q["system"]) + str(q["size"]) + q["mk"] for q in cells])
            xr, yr = x.copy(), y.copy()
            for g in np.unique(sz):
                m = sz == g
                xr[m] -= x[m].mean()
                yr[m] -= y[m].mean()
            h["rho_within_size"] = spearman_boot(xr, yr)["rho"] if len(cells) >= 6 else None
            h["coverage_range"] = float(x.max() - x.min())
            h["pass_"] = bool(h["rho"] is not None and np.isfinite(h["rho"]) and h["rho"] >= c["analysis"]["h3_rho"])
            h["checks"] = diagnose_h3(h)
        h3[dom] = h
        need = c["analysis"]["chess_systems_needed"] if dom == "chess" else 1

        def agg(v):
            if not v:
                return "pending"
            return f"{sum(v)}/{len(v)} " + ("PASS" if sum(v) >= min(need, d["systems"]) else ("FAIL" if len(v) == d["systems"] else "so far"))

        dom_rows.append(dict(domain=dom, systems=d["systems"], H1=agg(d["H1"]), H2=agg(d["H2"]), H2c=agg(d["H2c"]) if dom == "chess" else "-",
                             H3=(f"rho {_fmt(h['rho'])} {_mark(h['pass_'])}" if h else "pending"), H9=agg(d["H9"]),
                             H2b=agg(d["H2b"]), H7=agg(d["H7"])))
    # unit status and failures
    kinds = {}
    for u in units:
        k = kinds.setdefault(u.kind, dict(kind=u.kind, total=0, done=0, failed=0, retry=0, pending=0, hours_done=0.0))
        k["total"] += 1
        stt = state(u.name)
        k["done" if stt == "done" else ("failed" if stt.startswith("failed") else ("retry" if stt.startswith("error") else "pending"))] += 1
        if rec.get(u.name):
            k["hours_done"] += rec[u.name].get("seconds", 0) / 3600
    fails = []
    for n, e in err.items():
        if e and not rec.get(n):
            fails.append(dict(unit=n, attempt=e.get("attempt"), permanent=e.get("permanent"), error=(e.get("error") or "")[:160],
                              likely=" / ".join(h["meaning"] for h in e.get("diagnosis", {}).get("likely", [])),
                              next=" / ".join(h["next_step"] for h in e.get("diagnosis", {}).get("likely", []))))
    # time projection from the smoke units
    proj_rows, tot = [], 0.0
    for dom, s in systems:
        sm = res(f"smoke/{dom}/{s}")
        if not sm:
            continue
        p = sm["projection"]
        tot += p["hours_training_total"] + p["hours_data_build"]
        proj_rows.append(dict(system=f"{dom}/{s}", data_build_h=p["hours_data_build"], **{k: v for k, v in p["hours_by_mode"].items()},
                              total_train_h=p["hours_training_total"],
                              steps_per_s=", ".join(f"{k} {v:.1f}" for k, v in sm["steps_per_s"].items()),
                              vram_gb=", ".join(f"{k} {v:.1f}" for k, v in sm["vram_gb"].items())))
    modes = sorted({k for r in proj_rows for k in r if "/" in k})
    # ---------------- write
    L = ["# Witness closure on real data: scoreboard\n\n",
         f"Updated {time.strftime('%Y-%m-%d %H:%M')} by {ctx.host}. {len(done)}/{len(units)} units done.\n\n",
         "## Domains (pre-registered verdicts)\n\n",
         md_table(dom_rows, ["domain", "systems", "H1", "H2", "H2c", "H3", "H9", "H2b", "H7"]),
         "\nChess needs the hypothesis to hold in at least "
         f"{c['analysis']['chess_systems_needed']} of 9 rule systems; each science domain has one system, and the science "
         "side passes when at least 2 of the 3 domains pass. H3 pools every cell of a domain (Spearman >= "
         f"{c['analysis']['h3_rho']}).\n\n## Systems\n\n",
         md_table(rows, ["system", "smoke", "H1", "H2", "H2_seeds", "H2c", "H9", "H2b", "H7"]),
         "\nPer-system reports with every number and the diagnosis of each failure: `reports/systems/`.\n"]
    for dom, h in h3.items():
        if h and not h["pass_"]:
            L.append(f"\n### H3 in {dom} failed: diagnosis\n\n" + checks_md(h["checks"]))
    L.append("\n## Units\n\n" + md_table(list(kinds.values()), ["kind", "total", "done", "failed", "retry", "pending", "hours_done"]))
    if fails:
        L.append("\n## Failed units (technical) and their likely cause\n\n" + md_table(fails, ["unit", "attempt", "permanent", "error", "likely", "next"]))
        L.append("\nFull tracebacks: `results/<unit>.error.json`.\n")
    L.append("\n## Time projection measured by the smoke stage (GPU hours, one machine)\n\n")
    if proj_rows:
        L.append(md_table(proj_rows, ["system", "data_build_h"] + modes + ["total_train_h", "steps_per_s", "vram_gb"]))
        L.append(f"\nTotal: **{tot:.1f} h** of work for one machine; with k machines running this notebook, about {tot:.1f}/k h "
                 "plus the analyses (CPU, minutes each).\n")
    else:
        L.append("_No smoke unit has finished yet._\n")
    md = "".join(L)
    for rel, data in (("reports/SCOREBOARD.md", md.encode()),
                      ("reports/scoreboard.json", json.dumps(_clean_nan(dict(domains=dom_rows, systems=rows, h3=h3, units=list(kinds.values()),
                                                                             failures=fails, projection=proj_rows, total_hours=tot)),
                                                             default=_json_default, indent=1).encode())):
        atomic_write_bytes(st._lpath(rel), data)
        st.put(rel)
    return md


UNIT_FUNCS.update(data=u_data, smoke=u_smoke, train=u_train, analysis=u_analysis,
                  deletion_analysis=u_deletion_analysis, curation_analysis=u_curation_analysis)
