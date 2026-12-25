# ---------------------------------------------------------------------------------------------------- NADEx as a cell
# Runs the official NADEx code (EACL 2026, github.com/AONE-NLP/TKG-NADEx) with the same three adapters as FreqDiff
# (plain-PyTorch DGL / torch_scatter / fitlog stand-ins, the two per-time history inputs computed in memory with the
# exact semantics of the authors' tri2seq.py and unseen_event.py, exact resume), plus the fixes the release needs before
# it can run at all. Every fix is a literal text replacement that must match exactly once; each is listed in
# NADEX_PORT_FIXES with the reason, and none changes the model, the training or the evaluation.
# Protocol (the authors' README): train with default flags (best epoch chosen on valid MRR, patience 20), then test the
# best checkpoint with the per-dataset flags the README gives. Both results are reported.
NADEX_URL = "https://github.com/AONE-NLP/TKG-NADEx.git"
NADEX_COMMIT = "0b1902007692387d5295230a88bba9f32ad378e7"
NADEX_NAME = {"ICEWS14": "ICEWS14", "ICEWS18": "ICEWS18", "ICEWS05-15": "ICEWS05_15", "GDELT": "GDELT"}
NADEX_ZIP = {"ICEWS14": "ICEWS14", "ICEWS18": "ICEWS18", "ICEWS05_15": "ICEWS05-15", "GDELT": "GDELT"}
# README test commands (the ICEWS05-15 one says "--dataset ICEWS14", a typo; its flags are used with ICEWS05_15)
NADEX_TEST_FLAGS = {
    "ICEWS14": ["--pattern_noise_radio", "2.0", "--seen_addition", "--refinements_radio", "1.5"],
    "ICEWS18": ["--refinements_radio", "2.0", "--seen_addition", "--pattern_noise_radio", "2.0"],
    "ICEWS05_15": ["--refinements_radio", "2.0", "--seen_addition", "--pattern_noise_radio", "0.5"],
    "GDELT": ["--refinements_radio", "2.0", "--seen_addition", "--pattern_noise_radio", "2.5"],
}
NADEX_PORT_FIXES = [   # (file, old, new, why)
    ("main_NADEx.py", "from src import utils_entity\n", "import utils_entity\n",
     "imports a package 'src' that does not exist as one; the module sits next to main_NADEx.py"),
    ("main_NADEx.py", "from model_dreamrec import create_model_diffu, Att_Diffuse_model\n",
     "from model_NADEx import create_model_diffu, Att_Diffuse_model\n",
     "module model_dreamrec is not in the release (ImportError); the model is in model_NADEx.py"),
    ("model_NADEx.py", "from difffu_dreamrec import DiffuRec\n", "from difffu_NADEx import DiffuRec\n",
     "module difffu_dreamrec is not in the release (ImportError); the diffusion code is in difffu_NADEx.py"),
    ("main_NADEx.py", '"/mnt/sdb/user_data/gyl/DiffuTKG/data/" + args.dataset + "/e-w-graph.txt"',
     '"./data/" + args.dataset + "/e-w-graph.txt"', "absolute path on the authors' machine"),
    ("utils_entity.py", 'knwlgrh.load_from_local("F:\\code\\TKG\\DiffuTKG-main\\data", dataset)',
     'knwlgrh.load_from_local("./data", dataset)', "Windows path on the authors' machine"),
]


def fetch_nadex(root, log):
    """Clone the authors' NADEx repository at the pinned commit and apply the port fixes (each must match once)."""
    repo = os.path.join(root, "TKG-NADEx")
    if not os.path.exists(os.path.join(repo, ".nadex_port_ok")):
        shutil.rmtree(repo, ignore_errors=True)
        tmp = repo + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(["git", "clone", "-q", NADEX_URL, tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "-q", NADEX_COMMIT], check=True)
        apply_nadex_fixes(tmp, log)
        with open(os.path.join(tmp, ".nadex_port_ok"), "w") as fh:
            fh.write(NADEX_COMMIT + "\n")
        os.replace(tmp, repo)
    log(f"NADEx code at {repo} (commit {NADEX_COMMIT[:7]}, {len(NADEX_PORT_FIXES)} port fixes applied)")
    return repo


def apply_nadex_fixes(repo, log):
    for f, a, b, why in NADEX_PORT_FIXES:
        p = os.path.join(repo, "src", f)
        text = open(p, encoding="utf-8").read()
        n = text.count(a)
        if n != 1:
            raise RuntimeError(f"NADEx port fix site in {f} found {n} times (expected 1): {a.strip()[:70]!r}")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text.replace(a, b))
        log(f"    NADEx fix in {f}: {why}")


def _prepare_nadex_data(repo, dsn, log):
    d = os.path.join(repo, "data", dsn)
    need = ("train.txt", "valid.txt", "test.txt", "entity2id.txt", "relation2id.txt", "stat.txt")
    missing = [f for f in need if not os.path.exists(os.path.join(d, f))]
    if missing:
        import zipfile
        zp = os.path.join(repo, "data", f"{NADEX_ZIP[dsn]}.zip")
        if not os.path.exists(zp):
            raise FileNotFoundError(f"NADEx archive {zp} is missing (needed because {d} lacks {missing})")
        with zipfile.ZipFile(zp) as z:
            z.extractall(d)
        log(f"    extracted {NADEX_ZIP[dsn]}.zip into data/{dsn} (the code only accepts the name {dsn})")
    if not os.path.exists(os.path.join(d, "e-w-graph.txt")) and os.path.exists(os.path.join(d, "ent2word.py")):
        import runpy, contextlib, io as _io   # ICEWS05-15 ships ent2word.py but not its output
        cwd = os.getcwd()
        try:
            os.chdir(d)
            with contextlib.redirect_stdout(_io.StringIO()):
                runpy.run_path(os.path.join(d, "ent2word.py"), run_name="__main__")
        finally:
            os.chdir(cwd)
        log(f"    built e-w-graph.txt for {dsn} with the authors' ent2word.py")
    sp_ = os.path.join(d, "stat.txt")
    with open(sp_) as fh:
        f = fh.readline().strip().split("\t")
    if len(f) != 2:
        with open(sp_, "w") as fh:
            fh.write(f"{f[0]}\t{f[1]}\n")
        log(f"    {dsn}: stat.txt trimmed to 'entities<TAB>relations' (it had {len(f)} fields)")
    return d


def nadex_preflight(repo, shims, ds, log):
    """Checks, before any training, every file NADEx reads for `ds` and that its code imports and loads the data."""
    dsn = NADEX_NAME[ds]
    src = os.path.join(repo, "src")
    need = [os.path.join(src, f) for f in ("main_NADEx.py", "model_NADEx.py", "difffu_NADEx.py", "utils_entity.py",
                                           "knowledge_graph.py", "regcn.py", "step_sample.py")]
    d = _prepare_nadex_data(repo, dsn, log)
    need += [os.path.join(d, f) for f in ("train.txt", "valid.txt", "test.txt", "entity2id.txt", "relation2id.txt",
                                          "stat.txt", "e-w-graph.txt")]
    miss = [p for p in need if not os.path.isfile(p) or os.path.getsize(p) == 0]
    if miss:
        raise RuntimeError(f"NADEx preflight for {ds}: missing or empty files: {miss}")
    for p in (shims, src):
        if p not in sys.path:
            sys.path.insert(0, p)
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        import utils_entity, knowledge_graph, model_NADEx, difffu_NADEx   # noqa: F401  (import errors surface here)
        data = utils_entity.load_data(dsn)
        ew = knowledge_graph._read_triplets_as_list(os.path.join(d, "e-w-graph.txt"), load_time=False)
        M = _load_patched_main(src, FDResume(None, log, label="NADEx"), "main_NADEx.py", NADEX_PATCHES)
        _nadex_args(src, dsn, 1, -1, 0, ())
    finally:
        os.chdir(cwd)
    log(f"    preflight NADEx {ds}: OK ({data.num_nodes} entities, {data.num_rels} relations, {len(data.train)} train "
        f"facts, {len(ew)} entity-word links, patched main loads)")
    return M is not None


# The FreqDiff resume patches, adapted to NADEx's loop (its per-epoch loss list is called `losses`), plus one patch on
# the authors' --test path that puts the trained best checkpoint where their code reads it.
NADEX_PATCHES = [(a, b.replace("idx, _skip, epoch_losses = _FD_RESUME.mid_epoch(epoch, idx, epoch_losses)",
                               "idx, _skip, losses = _FD_RESUME.mid_epoch(epoch, idx, losses)"))
                 for a, b in _FD_PATCHES] + [
    ("    if args.test:\n", "    if args.test:\n        _FD_RESUME.put_best(model_state_file)\n")]


def _nadex_args(src, dsn, epochs, gpu, seed, extra):
    text = open(os.path.join(src, "main_NADEx.py"), encoding="utf-8").read()
    ptxt = text[text.index("    parser = argparse.ArgumentParser"):text.index("    args = parser.parse_args()")]
    ns = {"argparse": argparse}
    exec("def _mk():\n" + ptxt + "    return parser\n", ns)
    return ns["_mk"]().parse_args(["--dataset", dsn, "--n_epochs", str(epochs), "--gpu", str(gpu), "--seed", str(seed),
                                   *extra])


def run_nadex(repo, shims, ds, epochs, seed, log, ck=None, test_only=False, topk=10, device_gpu=0, every_min=10,
              test_flags=None):
    """test_only=False: train with the authors' defaults (resumable) and test the best checkpoint with default flags.
    test_only=True: the authors' --test run of the trained best checkpoint with the README's flags for `ds`.
    Returns {split: dict(t, spo, ix, sc, true_sc, frank, rank)} for valid and test."""
    dsn = NADEX_NAME[ds]
    _prepare_nadex_data(repo, dsn, log)
    src = os.path.join(repo, "src")
    for p in (shims, src):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("TQDM_DISABLE", "1")
    import torch
    if not torch.cuda.is_available():   # the authors' code calls .cuda() and .to(args.gpu) unconditionally
        torch.Tensor.cuda = lambda self, *a, **k: self
        _to = torch.Tensor.to

        def _to_cpu(self, *a, **k):
            if a and isinstance(a[0], int):
                a = ("cpu",) + a[1:]
            return _to(self, *a, **k)
        torch.Tensor.to = _to_cpu
        device_gpu = -1
    resume = FDResume(ck, log, every_min, label="NADEx")
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        M = _load_patched_main(src, resume, "main_NADEx.py", NADEX_PATCHES)
        flags = NADEX_TEST_FLAGS[dsn] if test_flags is None else list(test_flags)
        extra = (["--test"] + flags) if test_only else []
        args = _nadex_args(src, dsn, epochs, device_gpu, seed, extra)
        return _run_with_hooks(M, args, dsn, log, topk, label="NADEx" + ((" (README test flags)" if test_flags is None else f" (test flags {flags})") if test_only else ""))
    finally:
        os.chdir(cwd)
