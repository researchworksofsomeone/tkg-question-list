"""Best-of-K audit on ICEWS05-15 with a deterministic, pinned entity-word graph .

Built from notebooks/bestofk_{model}_molab.py (same library, same audit code, same K = 20). Differences:
  * The authors' ent2word.py numbers words from a Python set, so e-w-graph.txt depends on PYTHONHASHSEED. Here it is
    built ONCE, in a subprocess with PYTHONHASHSEED=0, checked to be identical on a second build, uploaded to the bucket
    (state/e-w-graph.txt + word2id.txt) and from then on always restored from the bucket, for training, after any
    restart, and for the K-sample re-test. So training and test read the same word numbering.
  * The checkpoint is trained here (authors' defaults, the same runner and exact resume as freqdiff_seeds /
    nadex_seed{k}), then re-tested with K = 20 samples per test day in the same notebook.
Usage: python3 build_bestofk0515_nb.py MODEL SEED   (MODEL = freqdiff | nadex)"""
import re, sys
ROOT = "."
MODEL, S = sys.argv[1], int(sys.argv[2])
assert MODEL in ("freqdiff", "nadex")
P = f"bestofk0515_{MODEL}_seed{S}"
s = open(f"{ROOT}/notebooks/bestofk_{MODEL}_molab.py").read()


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:90], s.count(a))
    s = s.replace(a, b)


# ---- library: the pin hook, called by both data-preparation functions before ent2word.py would run
for fn in ("def _prepare_data(repo, ds, log):\n    d = os.path.join(repo, \"data\", ds)\n",
           "def _prepare_nadex_data(repo, dsn, log):\n    d = os.path.join(repo, \"data\", dsn)\n"):
    pass
a_fd = '    if not os.path.exists(os.path.join(d, "e-w-graph.txt")) and os.path.exists(os.path.join(d, "ent2word.py")):   # ICEWS05-15 ships ent2word.py but not its output\n'
a_nx = '    if not os.path.exists(os.path.join(d, "e-w-graph.txt")) and os.path.exists(os.path.join(d, "ent2word.py")):\n'
hook = '    if EW_HOOK is not None and os.path.exists(os.path.join(d, "ent2word.py")):   # pinned word graph\n        EW_HOOK(d)\n'
rep(a_fd, hook + a_fd)
rep(a_nx, hook + a_nx)
rep("FREQDIFF_COMMIT = \"0f63433\"\n", "FREQDIFF_COMMIT = \"0f63433\"\nEW_HOOK = None   # set by the notebook: restores the pinned e-w-graph.txt before any use\n")

# ---- intro
i = s.index("    # Best-of-K audit of"); j = s.index('    """)', i)
name = "FreqDiff" if MODEL == "freqdiff" else "NADEx"
train_t = ("about 2-4 h (authors' defaults: up to 100 epochs with early stopping; 2.6 min per epoch measured on molab)"
           if MODEL == "freqdiff" else "about 1.6 h (measured on molab for seed 1: early stop at epoch 32)")
test_t = "about 2 min (measured: 1.5 min per checkpoint)" if MODEL == "freqdiff" else "about 6 min (measured: 3.5-5.9 min)"
s = s[:i] + f"""    # Best-of-K audit of {name} on ICEWS05-15, seed {S}, with a pinned word graph (GPU)

    **Why.** In the first audit the ICEWS05-15 checkpoints could not be re-tested: the authors' `ent2word.py` numbers
    the words from a Python `set`, so `e-w-graph.txt` changes with `PYTHONHASHSEED` from one process to the next, and
    a checkpoint tested in a new process reads the wrong word embeddings (single-sample MRR fell from 41-48 to 22-29).
    This is the audit on ICEWS05-15 with this fixed.

    **What runs.**
    1. `e-w-graph.txt` is built once with the authors' `ent2word.py` in a subprocess with `PYTHONHASHSEED=0`, built a
       second time and compared byte for byte, and saved to the bucket. Every later use (training, any restart, the
       re-test) restores exactly this file.
    2. {name} is trained on ICEWS05-15 with the authors' defaults and seed {S} (same runner and exact resume as our
       reproduction runs), keeping the best-validation checkpoint.
    3. That checkpoint is re-tested with the authors' `--test` path patched in two lines: 20 diffusion samples per
       test day, every sample's ranks recorded. Their `get_total_rank_multi` is checked against the replay.

    **Integrity check that failed before.** The mean single-sample test MRR of the re-test must agree with the test
    MRR the training run itself reported (same process vs new process); the report prints both.

    **Time.** Training {train_t}; re-test {test_t}. Every phase is checkpointed to the bucket and resumes exactly.

    **Results** in `hf://buckets/<bucket>/{P}/`: `arrays/{MODEL}_ICEWS05-15_seed{S}.npz`, `results/`, `reports/`,
    `state/e-w-graph.txt`, `exports/`.
""" + s[j:]
rep("# Best-of-K audit (GPU): what the authors' unused test-time selection rule would report.",
    f"# Best-of-K audit on ICEWS05-15 with a pinned word graph ({name}, seed {S}, GPU).")

# ---- bucket cell: own prefix, no read-only views
rep('prefix="bestofk_audit", local_dir=_ld)', f'prefix="{P}", local_dir=_ld)')
rep("/bestofk_audit: {'OK' if _ok else 'FAILED'}", f"/{P}: {{'OK' if _ok else 'FAILED'}}")
i = s.index("    READ = {}   # one read-only view"); j = s.index("    return LOG_REL, MODEL, READ, STORE", i)
s = s[:i] + "    READ = {}\n" + s[j:]

# ---- preflight and run cells: replaced
i = s.index("    # ---- PREFLIGHT: every checkpoint present"); i = s.rfind("@app.cell", 0, i)
j = s.index("    # ---- REPORT and ZIP"); j = s.rfind("@app.cell", 0, j)
TRAIN = ("ev.run_freqdiff(REPO, SHIMS, DS, EPOCHS, ev.log, ck=_ck, topk=500, device_gpu=0, every_min=10, "
         "extra_argv=(\"--seed\", str(SEED)))" if MODEL == "freqdiff" else
         "ev.run_nadex(REPO, SHIMS, DS, EPOCHS, SEED, ev.log, ck=_ck, topk=10, device_gpu=0, every_min=10)\n"
         "        _fd = ev.run_nadex(REPO, SHIMS, DS, EPOCHS, SEED, ev.log, ck=_ck, test_only=True, topk=10, device_gpu=0)"
         "   # the README test flags, as in our reproduction and in the re-test")
CKCFG = ("dict(freqdiff=ev.FREQDIFF_COMMIT, seed=SEED, n_epochs=EPOCHS, top_k=500, every_min=10, ew='pinned-hashseed0')"
         if MODEL == "freqdiff" else
         "dict(nadex=ev.NADEX_COMMIT, seed=SEED, n_epochs=EPOCHS, top_k=10, every_min=10, ew='pinned-hashseed0')")
NEW = f'''@app.cell
def _(MODEL, STORE, WORK, au, ev, os, sys):
    # ---- PREFLIGHT: code, patch sites, the pinned word graph, data -----------------------------------------------------
    import shutil, hashlib, subprocess as _sp
    DS, SEED = "ICEWS05-15", {S}
    EPOCHS = int(os.environ.get("AUD_EPOCHS", "100"))   # authors' default; env: offline test hook only
    if os.environ.get("AUD_K"):                          # offline test hook only
        au.K_MAX = int(os.environ["AUD_K"]); au.K_LIST = tuple(k for k in au.K_LIST if k <= au.K_MAX) + (
            (au.K_MAX,) if au.K_MAX not in au.K_LIST else ())
    _repo_env = os.environ.get("AUD_FD_REPO" if MODEL == "freqdiff" else "AUD_NADEX_REPO")   # offline test hook only
    REPO = os.path.abspath(_repo_env) if _repo_env else (ev.fetch_freqdiff(WORK, ev.log) if MODEL == "freqdiff"
                                                         else ev.fetch_nadex(WORK, ev.log))
    SHIMS = ev.write_shims(WORK)
    au.check_patches(ev, REPO, MODEL)
    _PIN = ("e-w-graph.txt", "word2id.txt")

    def _sha(p):
        with open(p, "rb") as _f:
            return hashlib.sha256(_f.read()).hexdigest()

    def _build(d, out):
        """Run the authors' ent2word.py on a copy of its inputs with PYTHONHASHSEED=0; return {{file: path}}."""
        os.makedirs(out, exist_ok=True)
        for _f in ("ent2word.py", "entity2id.txt", "relation2id.txt"):
            shutil.copy(os.path.join(d, _f), os.path.join(out, _f))
        _r = _sp.run([sys.executable, "ent2word.py"], cwd=out, env=dict(os.environ, PYTHONHASHSEED="0"),
                     capture_output=True, text=True)
        if _r.returncode != 0:
            raise RuntimeError("ent2word.py failed:\\n" + _r.stdout + _r.stderr)
        return {{_f: os.path.join(out, _f) for _f in _PIN}}

    def _ew_hook(d):
        _rels = [f"state/{{_f}}" for _f in _PIN]
        if all(STORE.get(_r) for _r in _rels):          # pinned earlier: always restore exactly these files
            for _f, _r in zip(_PIN, _rels):
                if not os.path.exists(os.path.join(d, _f)) or _sha(os.path.join(d, _f)) != _sha(STORE._lpath(_r)):
                    shutil.copy(STORE._lpath(_r), os.path.join(d, _f))
            return
        _a = _build(d, os.path.join(WORK, "ew_build_a")); _b = _build(d, os.path.join(WORK, "ew_build_b"))
        for _f in _PIN:
            if _sha(_a[_f]) != _sha(_b[_f]):
                raise RuntimeError(f"{{_f}} differs between two builds with PYTHONHASHSEED=0")
        for _f, _r in zip(_PIN, _rels):
            os.makedirs(os.path.dirname(STORE._lpath(_r)), exist_ok=True)
            shutil.copy(_a[_f], STORE._lpath(_r))
            if not STORE.put(_r):
                raise RuntimeError(f"upload of {{_r}} failed")
            shutil.copy(_a[_f], os.path.join(d, _f))
        ev.log(f"    pinned {{', '.join(_PIN)}} (PYTHONHASHSEED=0, identical on two builds; sha256 of e-w-graph "
               f"{{_sha(_a['e-w-graph.txt'])[:16]}}) and saved them to the bucket")

    ev.EW_HOOK = _ew_hook
    _d = ev._prepare_data(REPO, DS, ev.log) if MODEL == "freqdiff" else ev._prepare_nadex_data(REPO, ev.NADEX_NAME[DS], ev.log)
    EW_SHA = _sha(os.path.join(_d, "e-w-graph.txt"))
    if EW_SHA != _sha(STORE._lpath("state/e-w-graph.txt")):
        raise RuntimeError("the data folder does not hold the pinned e-w-graph.txt")
    UNIT = dict(model=MODEL, ds=DS, seed=SEED, name=f"{{MODEL}}_{{DS}}_seed{{SEED}}")
    ev.log(f"preflight OK: code at {{REPO}}, patch sites found, pinned word graph in place (sha256 {{EW_SHA[:16]}}); "
           f"{{EPOCHS}} epochs, K = {{au.K_MAX}}")
    return DS, EPOCHS, EW_SHA, REPO, SEED, SHIMS, UNIT


@app.cell
def _(DS, EPOCHS, EW_SHA, LOG_REL, MODEL, REPO, SEED, SHIMS, STORE, UNIT, au, ev, np, os, pickle, time, torch):
    # ---- RUN: (1) train with the pinned word graph, (2) re-test the best checkpoint with K samples per day ---------------
    RESULTS = {{}}
    _ck = ev.PhaseCkpt(STORE, f"{{MODEL}}_{{DS}}_seed{{SEED}}", {CKCFG}, every_min=10, log=ev.log)
    _trel = f"results/{{UNIT['name']}}_train.json"
    _train = STORE.read_json(_trel)
    if not _train:
        ev.log(f"{{UNIT['name']}}: training with the pinned word graph")
        _t0 = time.time()
        _fd = {TRAIN}
        _tm = _fd["test"]["frank"]
        _train = dict(test_mrr=float(100 * np.mean(1.0 / np.asarray(_tm, float))),
                      valid_mrr=float(100 * np.mean(1.0 / np.asarray(_fd["valid"]["frank"], float))) if "valid" in _fd else None,
                      ew_sha256=EW_SHA, train_h=(time.time() - _t0) / 3600)
        if not STORE.write_json(_trel, _train):
            raise RuntimeError("upload of the training result failed")
        ev.log(f"{{UNIT['name']}}: trained; its own test MRR {{_train['test_mrr']:.2f}} ({{_train['train_h']:.2f}} h)")
    else:
        ev.log(f"{{UNIT['name']}}: trained earlier, test MRR {{_train['test_mrr']:.2f}}")
    if _train.get("ew_sha256") != EW_SHA:
        raise RuntimeError("the checkpoint was trained with a different e-w-graph.txt than the pinned one")
    _best = STORE._lpath(f"{{_ck.dir}}/fd_best.pkl")
    if not os.path.exists(_best) and not STORE.get(f"{{_ck.dir}}/fd_best.pkl"):
        raise FileNotFoundError("the trained best checkpoint is not in the bucket")
    _rel = f"arrays/{{UNIT['name']}}.npz"
    if _rel not in set(STORE.list("arrays/")):
        _prel = f"ckpt/{{UNIT['name']}}_partial.pkl"
        _partial = None
        if STORE.get(_prel):
            with open(STORE._lpath(_prel), "rb") as _f:
                _partial = pickle.load(_f)
            ev.log(f"{{UNIT['name']}}: continuing the re-test after {{len(_partial['days'])}} finished test days")

        def _save_partial(obj, _prel=_prel):
            _p = STORE._lpath(_prel)
            os.makedirs(os.path.dirname(_p), exist_ok=True)
            with open(_p + ".tmp", "wb") as _f:
                pickle.dump(obj, _f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(_p + ".tmp", _p)
            if not STORE.put(_prel):
                raise RuntimeError(f"upload of {{_prel}} failed")
        _t0 = time.time()
        _arr = au.run_unit(UNIT, ev, REPO, SHIMS, _best, ev.log, K=au.K_MAX, partial=_partial, save_partial=_save_partial,
                           every_min=float(os.environ.get("AUD_PARTIAL_MIN", "10")))   # env: offline test hook only
        _p = STORE._lpath(_rel)
        os.makedirs(os.path.dirname(_p), exist_ok=True)
        np.savez_compressed(_p + ".tmp.npz", **_arr)
        os.replace(_p + ".tmp.npz", _p)
        if not STORE.put(_rel):
            raise RuntimeError(f"upload of {{_rel}} failed")
        if _partial is not None or os.path.exists(STORE._lpath(_prel)):
            STORE.delete(_prel)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ev.log(f"{{UNIT['name']}}: re-test saved ({{(time.time() - _t0) / 60:.1f}} min)")
    STORE.get(_rel)
    with np.load(STORE._lpath(_rel)) as _z:
        _a = {{k: _z[k] for k in _z.files}}
    _r = au.analyse_unit(_a, MODEL, DS, SEED)
    _r["train_test_mrr_same_process"] = _train["test_mrr"]
    _r["ew_sha256"] = EW_SHA
    RESULTS[UNIT["name"]] = _r
    ev.log(f"    re-test single-sample mean {{_r['single_mean']:.2f}} vs the training run's own test {{_train['test_mrr']:.2f}} "
           f"(must agree within sampling noise); best-of-{{au.K_MAX}} {{_r['best_of_k'][str(au.K_MAX)]:.2f}}; paper {{_r.get('paper', '-')}}")
    if abs(_r["single_mean"] - _train["test_mrr"]) > 1.0:
        raise RuntimeError("re-test and training-time test MRR differ by more than 1 point: the word graph or the "
                           "checkpoint does not match")
    STORE.write_json(f"results/{{MODEL}}_units.json", RESULTS)
    STORE.put(LOG_REL)
    return (RESULTS,)


'''
s = s[:i] + NEW + s[j:]
rep('ev.log(f"report and zip uploaded: bestofk_audit/{_rr}, bestofk_audit/{_zr}")',
    f'ev.log(f"report and zip uploaded: {P}/{{_rr}}, {P}/{{_zr}}")')
assert "bestofk_audit" not in s.replace("bestofk_audit_", ""), [l for l in s.splitlines() if "bestofk_audit" in l][:5]
out = f"{ROOT}/notebooks/{P}_molab.py"
open(out, "w").write(s)
print("built", out)
