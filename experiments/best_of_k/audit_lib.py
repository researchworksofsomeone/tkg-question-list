"""Best-of-K audit of the released FreqDiff and NADEx evaluation (run log #128).

The released utils_entity.py of FreqDiff (commit 0f63433), NADEx (0b19020) and DiffuTKG ships
get_total_rank_multi(test_triples, score[K, n, N], ...). It ranks K diffusion samples of the same test day and returns
the ranks of the sample with the highest test MRR (raw MRR, then the filtered value of that sample). The same
best-of-K code sits commented out inside their get_total_rank. The released main.py draws one sample
(`for seed in range(1)`), and that is what our reproductions measured. This library re-runs the trained best
checkpoints with K_MAX samples per test day, records the filtered and raw rank of every sample for every question,
and computes post hoc:
  * single-sample MRR (what the released code reports, averaged over samples),
  * their selection rule at K = 1..K_MAX (expected value over random K-subsets of the K_MAX samples),
  * the honest K-sample ensemble (mean of the K score vectors; no label used),
  * the order-statistics law: gain(K) = sum_d n_d rho_d sigma_d e_K / N, with e_K = E[max of K standard normals],
    sigma_d the across-sample sd of day d's filtered MRR and rho_d its correlation with the raw MRR used to select,
  * the K that the law needs to close the paper-reproduction gap.
Their own get_total_rank_multi is run on the first K_CHECK samples of every CHECK_EVERY-th day, and the selection
replayed here must give the same value. Their own get_total_rank on sample 0 must give the same ranks as recorded.
"""
import os, sys, re, time, json, types, pickle, argparse
import numpy as np

K_MAX = 20
K_LIST = (1, 2, 3, 5, 10, 20)
ENS_K = (2, 5, 10, 20)
K_CHECK = 5
CHECK_EVERY = 10
N_DRAWS = 400          # joint random K-subset draws for E[best of K]
CHUNK = 5              # samples scored together (bounds GPU memory)

PAPER = {"freqdiff": {"ICEWS14": 50.9, "ICEWS18": 36.9, "ICEWS05-15": 54.7, "GDELT": 25.0},
         "nadex": {"ICEWS14": 49.03, "ICEWS18": 36.84, "ICEWS05-15": 52.17}}
# our earlier reproductions with the released one-sample code (test MRR x100, mean over seeds)
REPRO = {"freqdiff": {"ICEWS14": 44.00, "ICEWS18": 33.00, "ICEWS05-15": 48.28, "GDELT": 22.91},
         "nadex": {"ICEWS14": 38.39, "ICEWS18": 28.21, "ICEWS05-15": 41.16}}

_FD = {"ICEWS14": "d929cfff", "ICEWS18": "d929cfff", "ICEWS05-15": "d929cfff"}
UNITS = {
    "freqdiff": (
        [dict(model="freqdiff", ds=d, seed=2026, rel=f"closure_experts/ckpt/{d}_1e619462/fd_best.pkl")
         for d in ("ICEWS14", "ICEWS05-15", "ICEWS18")]
        + [dict(model="freqdiff", ds=d, seed=k, rel=f"freqdiff_seeds/ckpt/{d}_seed{k}_{h}/fd_best.pkl")
           for d in ("ICEWS14", "ICEWS05-15", "ICEWS18")
           for k, h in ((1, "d929cfff"), (2, "6b290580"), (3, "610d1feb"))]
        + [dict(model="freqdiff", ds="GDELT", seed=k, rel=f"gdelt_part{p}/ckpt/freqdiff_GDELT_seed{k}_{h}/fd_best.pkl")
           for p, k, h in ((1, 2026, "a845976b"), (2, 1, "8e990497"), (3, 2, "eaa9a875"), (4, 3, "8e390a6b"))]),
    "nadex": [dict(model="nadex", ds=d, seed=k, rel=f"nadex_seed{k}/ckpt/nadex_{d}_seed{k}_{h}/fd_best.pkl")
              for d in ("ICEWS14", "ICEWS05-15", "ICEWS18")
              for k, h in ((1, "4dfcd6f3"), (2, "eb937807"), (3, "d1539d06"))],
}
for _m in UNITS:   # run order: ICEWS14 first (fastest), GDELT last
    UNITS[_m].sort(key=lambda u: (["ICEWS14", "ICEWS05-15", "ICEWS18", "GDELT"].index(u["ds"]), u["seed"] % 2026))
    for _u in UNITS[_m]:
        _u["name"] = f"{_u['model']}_{_u['ds']}_seed{_u['seed']}"

# Text patches on the authors' main file (each site must be found exactly once).
_SAMPLE_LOOP = ("            for seed in range(1):\n", "            for seed in range(_AUD.k_for(time_idx)):\n")
_SCORE_LINE = ("            scores_rec_diffu = model.diffu_rep_pre(diffu_reps,ent_emb,history_tail_seq, one_hot_tail_seq)\n",
               "            scores_rec_diffu = _AUD.record(model, diffu_reps, ent_emb, history_tail_seq, one_hot_tail_seq, "
               "true_triples, all_ans_list[time_idx], query_time, time_idx)\n")
_SCORE_LINE = (_SCORE_LINE[0], _SCORE_LINE[1].replace("diffu_reps, ent_emb,", "diffu_reps, locals().get(\"ent_emb\"),"))
PATCHES = {
    "freqdiff": [_SAMPLE_LOOP, _SCORE_LINE,
                 ("    if args.test and not os.path.exists(model_state_file):\n",
                  "    if args.test:\n        _FD_RESUME.put_best(model_state_file)\n"
                  "    if args.test and not os.path.exists(model_state_file):\n")],
    "nadex": [_SAMPLE_LOOP, _SCORE_LINE,
              ("    if args.test:\n", "    if args.test:\n        _FD_RESUME.put_best(model_state_file)\n")],
}


class BestCk:
    """Stands in for PhaseCkpt: serves the trained best-validation checkpoint from a local file."""

    def __init__(self, path):
        self.path = path

    def load(self, name):
        if name != "fd_best":
            return None
        with open(self.path, "rb") as f:
            return pickle.load(f)


def _rng_get():
    import torch
    return dict(torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _rng_set(st):
    import torch
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


class Recorder:
    """Called by the patched test() once per test day with the K sample representations."""

    def __init__(self, U, K, nr, n_ent, n_days, log, partial=None, save_partial=None, every_min=10):
        self.U, self.K, self.nr, self.N, self.n_days, self.log = U, K, nr, n_ent, n_days, log
        self.days = [] if partial is None else list(partial["days"])
        self.start = len(self.days)
        self.resume_rng = None if partial is None else partial["rng"]
        self.save_partial, self.every, self.t_save = save_partial, every_min * 60, time.time()
        self.pending0, self.inside, self.mism0, self.checks = None, False, 0, [] if partial is None else list(partial["checks"])
        self.t0 = time.time()
        self.orig_rank = U.get_total_rank
        self.ens_k = [k for k in ENS_K if k <= K]

    # ---- hooks --------------------------------------------------------------------------------------------------
    def k_for(self, d):
        if d < self.start:
            return 0                       # finished in an earlier session: no sampling, no random numbers drawn
        if d == self.start and self.resume_rng is not None:
            _rng_set(self.resume_rng)      # the random state at the start of this day, saved by that session
            self.resume_rng = None
        return self.K

    def wrapped_rank(self, *a, **k):
        out = self.orig_rank(*a, **k)
        if self.pending0 is not None and not self.inside:
            got = out[1].detach().cpu().numpy().astype(np.int64)
            self.mism0 += int((got != self.pending0).sum())
            self.pending0 = None
        return out

    def _ranks(self, S, triples, all_ans):
        """Their filter and sort on a (k, n, N) stack: filtered and raw ranks, 1-indexed (same ops as _multi)."""
        import torch
        fr, rr = [], []
        tgt = triples[:, 2]
        for b in range(0, S.shape[1], 1000):
            fsb, sc = self.U.filter_score_obj_multi(triples[b:b + 1000], S[:, b:b + 1000].clone(), all_ans)
            fr.append(self.U.sort_and_rank_multi(fsb, tgt[b:b + 1000]))
            rr.append(self.U.sort_and_rank_multi(sc, tgt[b:b + 1000]))
            del fsb, sc
        return torch.cat(fr, -1) + 1, torch.cat(rr, -1) + 1

    def record(self, model, reps, ent_emb, hts, ohts, triples, all_ans, qtime, d):
        import torch
        n = len(triples)
        if d < self.start:
            return torch.zeros((n, self.N), device=triples.device)
        assert len(reps) == self.K, (len(reps), self.K)
        FR, RR, ens = [], [], {}
        cum = None
        S5 = None
        for c0 in range(0, self.K, CHUNK):
            S = torch.stack([model.diffu_rep_pre([r], ent_emb, hts, ohts) for r in reps[c0:c0 + CHUNK]])
            if c0 == 0:
                keep0 = S[0].clone()
                kc = min(K_CHECK, S.shape[0])
                if d % CHECK_EVERY == 0 and kc >= 2:
                    S5 = S[:kc].clone()
            f, r = self._ranks(S, triples, all_ans)
            FR.append(f.cpu()); RR.append(r.cpu())
            for j in range(S.shape[0]):
                cum = S[j].clone() if cum is None else cum + S[j]
                k = c0 + j + 1
                if k in ENS_K:
                    self.inside = True
                    _, efr, _, _ = self.orig_rank(triples, cum / k, all_ans, eval_bz=1000, select_type=3,
                                                  num_rel=self.nr, filer=True)
                    self.inside = False
                    ens[k] = efr.cpu().numpy().astype(np.int32)
            del S, f, r
        FR = torch.cat(FR, 0)
        RR = torch.cat(RR, 0)
        if S5 is not None:                 # their own function on the first K_CHECK samples vs the replay here
            self.inside = True
            # eval_bz = n: their _multi slices the sample axis by question batches, so it only works in one batch
            fm, _, _, _ = self.U.get_total_rank_multi(triples, S5, all_ans, eval_bz=max(1000, n), select_type=3,
                                                      num_rel=self.nr, filer=True)
            self.inside = False
            sel = int(torch.argmax(torch.mean(1.0 / RR[:S5.shape[0]].float(), -1)))
            mine = float(torch.mean(1.0 / FR[sel].float()))
            self.checks.append((d, float(fm), mine))
            if abs(float(fm) - mine) > 1e-6:
                raise RuntimeError(f"day {d}: their get_total_rank_multi gives {fm:.6f}, the replay gives {mine:.6f}")
            del S5
        self.days.append(dict(qtime=int(qtime), FR=FR.numpy().astype(np.int32), RR=RR.numpy().astype(np.int32),
                              ENS=np.stack([ens[k] for k in self.ens_k]).astype(np.int32) if self.ens_k
                              else np.zeros((0, n), np.int32)))
        self.pending0 = FR[0].numpy().astype(np.int64)
        done = len(self.days)
        if done == self.n_days or done % max(1, self.n_days // 10) == 0:
            el = time.time() - self.t0
            self.log(f"      day {done}/{self.n_days}: {el / 60:.1f} min this session, about "
                     f"{el / max(1, done - self.start) * (self.n_days - done) / 60:.1f} min left")
        if self.save_partial is not None and done < self.n_days and time.time() - self.t_save > self.every:
            self.save_partial(dict(days=self.days, rng=_rng_get(), checks=self.checks))
            self.t_save = time.time()
        return keep0


def _install_loaders(M, ev, ds, his_max_len):
    """The authors read per-day history files made by their unseen_event.py; these hooks compute the same arrays
    from the data in memory (as in all our earlier FreqDiff/NADEx runs)."""
    data = M.utils_entity.load_data(ds)
    tl, vl, sl = (M.utils_entity.split_by_time(x) for x in (data.train, data.valid, data.test))
    times = np.concatenate([np.array(sorted(set(x[:, 3]))) for x in (data.train, data.valid, data.test)])
    nr = data.num_rels
    seen = ev.SeenSeq(tl + vl + sl, times, nr, his_max_len)
    allf = np.concatenate([data.train, data.valid, data.test])[:, :4]
    inv = allf[:, [2, 1, 0, 3]].copy(); inv[:, 1] += nr
    tail = ev.TailHist(np.concatenate([allf, inv]), data.num_nodes, 2 * nr)

    class _NP(types.ModuleType):
        def __getattr__(self, k):
            return getattr(np, k)

        def load(self, path, *a, **k):
            m = re.search(r"h_r_seen_triple_(-?\d+)", str(path))
            if not m:
                return np.load(path, *a, **k)
            t = int(m.group(1))

            class _A:
                def tolist(s2):
                    return s2

                def toarray(s2):
                    arr = seen.get(t, len(seen.rows[seen.pos[t]]))
                    return arr.reshape(arr.shape[0], -1)
            return _A()

    class _SP(types.ModuleType):
        def __getattr__(self, k):
            import scipy.sparse as sp
            return getattr(sp, k)

        def load_npz(self, path):
            t = int(re.search(r"h_r_history_seq_(-?\d+)", str(path)).group(1))

            class _B:
                def __getitem__(s2, rows):
                    rows = np.asarray(rows).astype(np.int64)

                    class _C:
                        def todense(s3):
                            return tail.dense(rows, t)
                    return _C()
            return _B()

    M.np, M.sp = _NP("np"), _SP("sp")
    M.write_pred_text = lambda *a, **k: None
    return data, len(sl)


def _args(src, main_file, argv):
    text = open(os.path.join(src, main_file), encoding="utf-8").read()
    ptxt = text[text.index("    parser = argparse.ArgumentParser"):text.index("    args = parser.parse_args()")]
    ns = {"argparse": argparse}
    exec("def _mk():\n" + ptxt + "    return parser\n", ns)
    return ns["_mk"]().parse_args(argv)


def check_patches(ev, repo, model):
    main_file = "main.py" if model == "freqdiff" else "main_NADEx.py"
    text = open(os.path.join(repo, "src", main_file), encoding="utf-8").read()
    for a, _ in PATCHES[model]:
        n = text.count(a)
        if n != 1:
            raise RuntimeError(f"{model} {main_file}: patch site found {n} times (expected 1): {a.strip()[:70]!r}")
    return main_file


def run_unit(u, ev, repo, shims, ckpt_path, log, K=K_MAX, partial=None, save_partial=None, every_min=10):
    """Test-only run of one trained checkpoint with K samples per test day. Returns the arrays to save."""
    model, ds, seed = u["model"], u["ds"], u["seed"]
    import torch
    gpu = 0
    if not torch.cuda.is_available():  # offline code test only: the authors call .cuda() unconditionally
        if os.environ.get("AUD_ALLOW_CPU") != "1":
            raise RuntimeError("no GPU: this notebook must run on a GPU machine")
        torch.Tensor.cuda = lambda self, *a, **k: self
        _to = torch.Tensor.to

        def _to_cpu(self, *a, **k):
            if a and isinstance(a[0], int):
                a = ("cpu",) + a[1:]
            return _to(self, *a, **k)
        torch.Tensor.to = _to_cpu
        gpu = -1
    if model == "freqdiff":
        dsn = ds
        ev._prepare_data(repo, ds, log)
    else:
        dsn = ev.NADEX_NAME[ds]
        ev._prepare_nadex_data(repo, dsn, log)
    src = os.path.join(repo, "src")
    for p in (shims, src):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("TQDM_DISABLE", "1")
    main_file = check_patches(ev, repo, model)
    resume = ev.FDResume(BestCk(ckpt_path), log, label=model)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        M = ev._load_patched_main(src, resume, main_file, PATCHES[model])
        argv = ["--dataset", dsn, "--n_epochs", "1", "--gpu", str(gpu), "--test"]
        if model == "freqdiff":
            argv += ["--seed", str(seed)]
        else:
            argv += ["--seed", str(seed)] + list(ev.NADEX_TEST_FLAGS[dsn])
        args = _args(src, main_file, argv)
        data, n_days = _install_loaders(M, ev, dsn, args.his_max_len)
        rec = Recorder(M.utils_entity, K, data.num_rels, data.num_nodes, n_days, log, partial, save_partial, every_min)
        M._AUD = rec
        M.utils_entity.get_total_rank = rec.wrapped_rank
        t0 = time.time()
        try:
            M.run_experiment(args)
        finally:
            M.utils_entity.get_total_rank = rec.orig_rank
    finally:
        os.chdir(cwd)
    if len(rec.days) != n_days:
        raise RuntimeError(f"{u['name']}: {len(rec.days)} test days recorded, expected {n_days}")
    n = np.array([d["FR"].shape[1] for d in rec.days])
    if rec.mism0 > max(2, int(1e-4 * n.sum())):
        raise RuntimeError(f"{u['name']}: their get_total_rank on sample 0 disagrees with the recorded ranks on "
                           f"{rec.mism0} of {n.sum()} questions")
    out = dict(qtime=np.array([d["qtime"] for d in rec.days]), n=n,
               FR=np.concatenate([d["FR"] for d in rec.days], 1), RR=np.concatenate([d["RR"] for d in rec.days], 1),
               ENS=np.concatenate([d["ENS"] for d in rec.days], 1), ens_k=np.array(rec.ens_k, np.int64),
               checks=np.array(rec.checks, np.float64).reshape(-1, 3), mism0=np.array(rec.mism0),
               seconds=np.array(time.time() - t0), K=np.array(K))
    log(f"    {u['name']}: {n.sum()} test questions, {len(n)} days, K = {K}; their function matched the replay on "
        f"{len(rec.checks)} check days; sample-0 rank mismatches {rec.mism0}; {(time.time() - t0) / 60:.1f} min")
    return out


# ------------------------------------------------------------------------------------------------- analysis
def e_max(K):
    """E[max of K iid standard normals], by quadrature (exact to ~1e-9 for K up to 1e15)."""
    from scipy.stats import norm
    x = np.linspace(-12, 12, 200001)
    if K == 1:
        return 0.0
    logF = norm.logcdf(x)
    dens = K * norm.pdf(x) * np.exp((K - 1) * logF)
    return float(np.trapezoid(x * dens, x) if hasattr(np, "trapezoid") else np.trapz(x * dens, x))


def k_needed(target_e):
    """Smallest K (on a log grid up to 1e15) with e_max(K) >= target_e; None if beyond 1e15."""
    if target_e <= 0:
        return 1
    lo, hi = 1, 10 ** 15
    if e_max(hi) < target_e:
        return None
    while hi / lo > 1.01 and hi - lo > 1:
        mid = int(np.sqrt(lo * hi)) if hi > 100 * lo else (lo + hi) // 2
        if e_max(mid) >= target_e:
            hi = mid
        else:
            lo = mid
    return hi


def analyse_unit(a, model, ds, seed=0):
    rng = np.random.default_rng(1234 + seed)
    FR, RR, n = a["FR"].astype(np.float64), a["RR"].astype(np.float64), a["n"]
    K, N = FR.shape[0], int(n.sum())
    off = np.concatenate([[0], np.cumsum(n)])
    D = len(n)
    SF = np.stack([(1.0 / FR[:, off[d]:off[d + 1]]).sum(1) for d in range(D)])     # (D, K) filtered RR sums
    SR = np.stack([(1.0 / RR[:, off[d]:off[d + 1]]).sum(1) for d in range(D)])     # (D, K) raw RR sums (selection)
    single = SF.sum(0) / N * 100                                                     # per-sample test MRR
    mu = float(single.mean())
    out = dict(model=model, ds=ds, seed=seed, N=N, days=D, K=K, single_mean=mu,
               single_sd=float(single.std(ddof=1)) if K > 1 else 0.0)
    best, oracle = {}, {}
    for k in K_LIST:
        if k > K:
            continue
        vals, ovals = [], []
        draws = 1 if k == K else N_DRAWS
        for _ in range(draws):
            idx = np.argsort(rng.random((D, K)), 1)[:, :k] if k < K else np.tile(np.arange(K), (D, 1))
            # torch.argmax over the subset in stacking order: first maximum wins (np.argmax does the same)
            sel = idx[np.arange(D), np.argmax(np.take_along_axis(SR / n[:, None], idx, 1).astype(np.float32), 1)]
            vals.append(SF[np.arange(D), sel].sum() / N * 100)
            osel = idx[np.arange(D), np.argmax(np.take_along_axis(SF, idx, 1), 1)]
            ovals.append(SF[np.arange(D), osel].sum() / N * 100)
        best[k] = (float(np.mean(vals)), float(np.std(vals)))
        oracle[k] = float(np.mean(ovals))
    out["best_of_k"] = {str(k): v[0] for k, v in best.items()}
    out["best_of_k_draw_sd"] = {str(k): v[1] for k, v in best.items()}
    out["oracle_filtered_of_k"] = {str(k): v for k, v in oracle.items()}
    out["ensemble"] = {str(k): float(np.mean(1.0 / a["ENS"][i].astype(np.float64)) * 100)
                       for i, k in enumerate(a["ens_k"]) if k <= K}
    # order-statistics law
    f = SF / n[:, None]
    r = SR / n[:, None]
    sd_f = f.std(1, ddof=1)
    cf, cr = f - f.mean(1, keepdims=True), r - r.mean(1, keepdims=True)
    den = np.sqrt((cf ** 2).sum(1) * (cr ** 2).sum(1))
    rho = np.where(den > 0, (cf * cr).sum(1) / np.where(den > 0, den, 1), 0.0)
    A = float((n * rho * sd_f).sum() / N * 100)            # predicted gain per unit of e_K, in MRR points
    out["law_A"] = A
    out["law"] = {str(k): dict(pred=A * e_max(k), meas=best[k][0] - mu) for k in best if k > 1}
    # sqrt(n) law: the day's sd from the per-question across-sample variance, if questions' noise is independent
    tau2 = np.array([(1.0 / FR[:, off[d]:off[d + 1]]).var(0, ddof=1).mean() for d in range(D)])
    pred_sd = np.sqrt(tau2 / n)
    out["sqrt_n_ratio"] = float((n * sd_f).sum() / max(1e-12, (n * pred_sd).sum()))
    out["rho_mean"] = float((n * rho).sum() / N)
    out["tau_mean"] = float(np.sqrt((n * tau2).sum() / N))
    paper = PAPER.get(model, {}).get(ds)
    if paper is not None:
        gap = paper - mu
        out["paper"], out["gap"] = paper, gap
        out["gap_closed"] = {str(k): (best[k][0] - mu) / gap if gap > 0 else None for k in best}
        out["K_needed_by_law"] = k_needed(gap / A) if A > 0 and gap > 0 else None
    chk = a["checks"]
    out["check_days"] = int(len(chk))
    out["check_max_diff"] = float(np.abs(chk[:, 1] - chk[:, 2]).max()) if len(chk) else None
    out["sample0_mismatch"] = int(a["mism0"])
    out["minutes"] = float(a["seconds"]) / 60
    return out


def summarise(results):
    """results: {unit name: analyse_unit output}. Groups by (model, dataset), mean and sd over seeds, verdicts."""
    groups = {}
    for r in results.values():
        groups.setdefault((r["model"], r["ds"]), []).append(r)
    S = {}
    for (m, ds), rs in groups.items():
        def ms(get):
            v = np.array([get(r) for r in rs], np.float64)
            return [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
        Ks = sorted({int(k) for r in rs for k in r["best_of_k"]})
        g = dict(model=m, ds=ds, seeds=sorted(r["seed"] for r in rs), single=ms(lambda r: r["single_mean"]),
                 best_of_k={str(k): ms(lambda r, k=k: r["best_of_k"][str(k)]) for k in Ks},
                 ensemble={k: ms(lambda r, k=k: r["ensemble"][k]) for k in rs[0]["ensemble"]},
                 law_A=ms(lambda r: r["law_A"]), sqrt_n_ratio=ms(lambda r: r["sqrt_n_ratio"]),
                 paper=rs[0].get("paper"), repro=REPRO.get(m, {}).get(ds))
        if g["paper"] is not None:
            gap = g["paper"] - g["single"][0]
            kmax = str(max(Ks))
            g["gap"] = gap
            g["gap_closed_at_Kmax"] = (g["best_of_k"][kmax][0] - g["single"][0]) / gap if gap > 0 else None
            kn = [r.get("K_needed_by_law") for r in rs]
            g["K_needed_by_law"] = None if any(k is None for k in kn) else int(np.median(kn))
        law_ok = []
        for r in rs:
            for k, v in r["law"].items():
                if v["meas"] > 0.05:
                    law_ok.append(abs(v["pred"] / v["meas"] - 1) <= 0.2)
        g["law_within_20pct"] = [int(sum(law_ok)), len(law_ok)]
        S[f"{m}|{ds}"] = g
    verdict = {}
    for m in sorted({g["model"] for g in S.values()}):
        icews = [g for g in S.values() if g["model"] == m and g["ds"].startswith("ICEWS") and g.get("gap_closed_at_Kmax") is not None]
        half = sum(g["gap_closed_at_Kmax"] >= 0.5 for g in icews)
        quarter = sum(g["gap_closed_at_Kmax"] >= 0.25 for g in icews)
        if len(icews) < 3:
            verdict[m] = f"incomplete ({len(icews)} of 3 ICEWS datasets)"
        elif half >= 2:
            verdict[m] = "H-sel SUPPORTED: best-of-K selection on test closes >= 50% of the gap on >= 2 of 3 ICEWS sets"
        elif quarter == 0:
            verdict[m] = "H-sel REJECTED: best-of-K selection closes < 25% of the gap on every ICEWS set"
        else:
            verdict[m] = f"H-sel PARTIAL: >= 50% on {half}, >= 25% on {quarter} of 3 ICEWS sets"
    return S, verdict


def report(results, S, verdict, kmax):
    L = ["# Best-of-K audit of the released FreqDiff and NADEx evaluation", "",
         "Test MRR x100. *single* = one diffusion sample per question, as the released main.py runs (mean over the "
         f"{kmax} recorded samples, then over seeds). *best-of-K* = their unused get_total_rank_multi: per test day, "
         "keep the sample with the highest test MRR (expected value over random K-subsets). *ensemble-K* = mean of "
         "K score vectors (uses no label; a legitimate test-time method). Paper = the number in their paper.", "",
         "## Verdict (pre-registered in run log #128)", ""]
    L += [f"- **{m}**: {v}" for m, v in verdict.items()]
    L += ["", "## Main table (mean ± sd over seeds)", ""]
    ks = [k for k in K_LIST if k <= kmax and k > 1]
    ek_all = sorted({int(k) for g in S.values() for k in g["ensemble"]})
    L.append("| model | dataset | seeds | paper | our earlier repro | single | " + " | ".join(f"best-of-{k}" for k in ks)
             + f" | ensemble-{ek_all[-1] if ek_all else '-'} | gap closed at K={kmax} | K the law needs |")
    L.append("|" + "---|" * (9 + len(ks)))
    for key in sorted(S, key=lambda x: (x.split("|")[0], ["ICEWS14", "ICEWS05-15", "ICEWS18", "GDELT"].index(x.split("|")[1]))):
        g = S[key]
        f = lambda v: f"{v[0]:.2f} ± {v[1]:.2f}"
        ek = str(ek_all[-1]) if ek_all else None
        gc = g.get("gap_closed_at_Kmax")
        kn = g.get("K_needed_by_law")
        L.append(f"| {g['model']} | {g['ds']} | {len(g['seeds'])} | {g['paper'] if g['paper'] is not None else '-'} | "
                 f"{g['repro'] if g['repro'] is not None else '-'} | {f(g['single'])} | "
                 + " | ".join(f(g["best_of_k"][str(k)]) if str(k) in g["best_of_k"] else "-" for k in ks)
                 + f" | {f(g['ensemble'][ek]) if ek in g['ensemble'] else '-'} | {('%.0f%%' % (100 * gc)) if gc is not None else '-'} | "
                 + (f"{kn:.3g}" if kn is not None else ("> 1e15" if g["paper"] is not None else "-")) + " |")
    L += ["", "## Order-statistics law: predicted vs measured gain of best-of-K (MRR points)", "",
          "gain(K) = Σ_d n_d ρ_d σ_d e_K / N. σ_d: across-sample sd of day d's filtered MRR; ρ_d: its correlation with "
          "the raw MRR that selects; e_K = E[max of K standard normals]. The √n ratio compares the measured σ_d with "
          "τ_d/√n_d (per-question noise independent across questions); 1.0 means the day-level spread is pure "
          "per-question sampling noise.", "",
          "| unit | ρ (mean) | τ (per-question RR sd) | √n ratio | " + " | ".join(f"K={k} pred / meas" for k in ks) + " |",
          "|" + "---|" * (4 + len(ks))]
    for name in sorted(results):
        r = results[name]
        L.append(f"| {name} | {r['rho_mean']:.2f} | {r['tau_mean']:.3f} | {r['sqrt_n_ratio']:.2f} | "
                 + " | ".join(f"{r['law'][str(k)]['pred']:.2f} / {r['law'][str(k)]['meas']:.2f}" if str(k) in r["law"] else "-"
                              for k in ks) + " |")
    L += ["", "## Integrity checks", ""]
    for name in sorted(results):
        r = results[name]
        L.append(f"- {name}: their get_total_rank_multi matched the replayed selection on {r['check_days']} check days "
                 f"(max |diff| {r['check_max_diff'] if r['check_max_diff'] is not None else float('nan'):.1e}); "
                 f"their get_total_rank on sample 0 disagreed with the recorded ranks on {r['sample0_mismatch']} "
                 f"questions; {r['minutes']:.1f} min")
    return "\n".join(L) + "\n"
