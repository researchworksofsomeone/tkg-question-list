"""Builds not_in_paper/notebooks/recurrency_baseline_molab.py: the Recurrency baseline of Gastinger et al. (IJCAI 2024, "History
repeats itself"), from the authors' public code at a pinned commit, rerun under our protocol on ICEWS14, ICEWS18,
ICEWS05-15, YAGO, WIKI (CPU). Usage: python3 build_recurrency_nb.py"""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = "not_in_paper/notebooks"
TOKEN = ""

NB = r'''import marimo

__generated_with = "0.9.0"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    mo.md(r"""
    # Recurrency baseline (Gastinger et al., IJCAI 2024), rerun under our protocol (CPU)

    **What runs.** The authors' public code (github.com/nec-research/recurrency_baseline_tkg, pinned commit), exactly
    as their `run.sh`: (1) `write_baseline_rules.py` (the direct-recurrency rule for every relation), (2)
    `parameter_selection.py` (their grid over lambda and alpha, per relation, chosen on the VALIDATION set), (3)
    `test.py -psi y -b y` (the combined psi+xi baseline with the learned values) on the test set. Nothing in their
    method, grid or selection is changed.

    **Datasets.** ICEWS14, ICEWS18, YAGO, WIKI ship with their repository; ICEWS05-15 is not in it, so its RE-GCN
    split (the same one every other method in our tables uses) is copied in and their scripts are pointed at it.
    GDELT is left out: their test step keeps one full score vector per test question in memory, about 18 GB for GDELT.

    **Two numbers per dataset.** Their own MRR (their `compute_mrr`: time-aware filter, ties broken by sort order) and
    ours from the same scores (time-aware filter, ties counted half, the rule we use for every method). Hits@1/3/10 too.

    **Time and memory.** Measured per step in the log. Their code is deterministic (no random numbers), so a rerun after
    any stop gives identical results; every finished step (rules, learned configs, scores, result) is saved to the
    bucket and skipped on a rerun. No buttons, no retries: any failure stops the notebook with the full error.

    **Results.** `hf://buckets/<bucket>/recurrency_baseline/`: `results/*.json`, `reports/REPORT.md`, `logs/`.
    """)
    return (mo,)


@app.cell
def _():
    import os, sys, subprocess, importlib, json, time, shutil, re, tarfile, urllib.request, socket, io
    for _pkg in ("ray", "joblib", "xlsxwriter"):
        try:
            importlib.import_module(_pkg)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", _pkg], check=True)
    import numpy as np
    WORK = os.path.abspath(os.environ.get("RC_WORK", "rc_work"))
    os.makedirs(WORK, exist_ok=True)
    NCPU = os.cpu_count() or 2
    _T0 = time.time()
    LOGF = os.path.join(WORK, "run.log")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - _T0) / 60:6.1f}m] {m}"
        print(line, flush=True)
        with open(LOGF, "a") as f:
            f.write(line + "\n")
    log(f"{NCPU} CPUs")
    return LOGF, NCPU, WORK, io, json, log, np, os, re, shutil, socket, subprocess, sys, tarfile, time, urllib


@app.cell
def _(WORK, log, os, shutil):
    # ---- BUCKET: set HF_BUCKET and HF_TOKEN, or the *_LOCAL_BUCKET folder below. ----------
    os.environ["HF_BUCKET"] = os.environ.get("HF_BUCKET", "")
    os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
    from huggingface_hub import HfApi, download_bucket_files
    PREFIX = "recurrency_baseline"
    _local = os.environ.get("RC_LOCAL_BUCKET")   # a folder to use instead of a bucket

    class Store:
        def __init__(self):
            self.api = None if _local else HfApi(token=os.environ["HF_TOKEN"])

        def lpath(self, rel):
            return os.path.join(WORK, "mirror", PREFIX, *rel.split("/"))

        def put(self, rel):
            src = self.lpath(rel)
            if _local:
                dst = os.path.join(_local, PREFIX, *rel.split("/")); os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(src, dst)
            else:
                self.api.batch_bucket_files(os.environ["HF_BUCKET"], add=[(src, f"{PREFIX}/{rel}")])

        def files(self, sub=""):
            if _local:
                base = os.path.join(_local, PREFIX)
                return {os.path.relpath(os.path.join(d, f), base).replace(os.sep, "/") for d, _, fs in os.walk(base) for f in fs}
            return {it.path[len(PREFIX) + 1:] for it in self.api.list_bucket_tree(os.environ["HF_BUCKET"], prefix=f"{PREFIX}/{sub}".rstrip("/"), recursive=True)
                    if getattr(it, "size", None) is not None}

        def get(self, rel):
            dst = self.lpath(rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
            if _local:
                shutil.copyfile(os.path.join(_local, PREFIX, *rel.split("/")), dst)
            else:
                download_bucket_files(os.environ["HF_BUCKET"], [(f"{PREFIX}/{rel}", dst + ".part")], token=os.environ["HF_TOKEN"])
                os.replace(dst + ".part", dst)
            return dst

        def write_bytes(self, rel, data):
            p = self.lpath(rel); os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + ".tmp", "wb") as f:
                f.write(data)
            os.replace(p + ".tmp", p); self.put(rel)

    STORE = Store()
    import time as _t
    _probe = f"probe/{int(_t.time())}.txt"
    STORE.write_bytes(_probe, b"probe")
    if _probe not in STORE.files("probe"):
        raise RuntimeError("bucket probe: the test file was uploaded but is not listed")
    if not _local:
        STORE.api.batch_bucket_files(os.environ["HF_BUCKET"], delete=[f"{PREFIX}/{_probe}"])
    log(f"bucket {'(local test folder)' if _local else os.environ['HF_BUCKET']}/{PREFIX}: write, list and delete OK")
    return PREFIX, STORE


@app.cell
def _(WORK, log, os, shutil, subprocess, tarfile, urllib):
    # ---- CODE AND DATA ------------------------------------------------------------------------------------------------
    REPO_URL = "https://github.com/nec-research/recurrency_baseline_tkg.git"
    COMMIT = "5f196393cf1bd7b8faa13a81ceaf1e7957319785"
    REPO = os.path.join(WORK, "recurrency_baseline_tkg")
    if not os.path.exists(os.path.join(REPO, "src", "test.py")):
        shutil.rmtree(REPO + ".tmp", ignore_errors=True)
        subprocess.run(["git", "clone", "-q", REPO_URL, REPO + ".tmp"], check=True)
        subprocess.run(["git", "-C", REPO + ".tmp", "checkout", "-q", COMMIT], check=True)
        os.replace(REPO + ".tmp", REPO)
    _head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if _head != COMMIT:
        raise RuntimeError(f"repository at {_head}, expected {COMMIT}")
    # ICEWS05-15: the RE-GCN split (not shipped by the authors)
    _d = os.path.join(REPO, "data", "ICEWS05-15")
    if not os.path.exists(os.path.join(_d, "test.txt")):
        _tgz = os.path.join(WORK, "regcn.tgz")
        if not os.path.exists(_tgz):
            urllib.request.urlretrieve("https://github.com/Lee-zix/RE-GCN/raw/master/data-release.tar.gz", _tgz + ".part")
            os.replace(_tgz + ".part", _tgz)
        with tarfile.open(_tgz) as _f:
            _m = [m for m in _f.getmembers() if m.name.startswith("data/ICEWS05-15/") and not os.path.basename(m.name).startswith("._")]
            _f.extractall(os.path.join(WORK, "regcn"), _m)
        os.makedirs(_d, exist_ok=True)
        for _fn in ("train.txt", "valid.txt", "test.txt", "stat.txt", "entity2id.txt", "relation2id.txt"):
            shutil.copyfile(os.path.join(WORK, "regcn", "data", "ICEWS05-15", _fn), os.path.join(_d, _fn))
    DATASETS = ["ICEWS14", "YAGO", "WIKI", "ICEWS18", "ICEWS05-15"]
    if os.environ.get("RC_DATASETS"):   # test hook
        DATASETS = os.environ["RC_DATASETS"].split(",")
    for _ds in DATASETS:
        for _fn in ("train.txt", "valid.txt", "test.txt", "stat.txt"):
            if not os.path.isfile(os.path.join(REPO, "data", _ds, _fn)):
                raise FileNotFoundError(f"{_ds}: {_fn} missing")
    log(f"code at commit {COMMIT[:10]}; preflight OK for {DATASETS}")
    return COMMIT, DATASETS, REPO


@app.cell
def _(REPO, os):
    # ---- OUR RANKING (ties counted half) FROM THEIR SCORES, inserted into their test.py after their own MRR --------------
    OUR_EVAL = r"""
import numpy as np, torch, json
from collections import defaultdict


def dump(scores_dict, test_data, path):
    # scores_dict: their dict "[s, r, o, t]" -> score vector over all nodes (test_data has the inverse quads too)
    truth = defaultdict(set)
    for s, r, o, t in test_data[:, :4].astype(np.int64):
        truth[(s, r, t)].add(o)
    keys = set()
    for s, r, o, t in test_data[:, :4].astype(np.int64):
        keys.add("[" + ", ".join(map(str, (s, r, o, t))) + "]")
    missing = [k for k in keys if k not in scores_dict]
    if missing:
        raise RuntimeError(f"{len(missing)} test queries have no score vector, e.g. {missing[:3]}")
    ranks = []
    for key in sorted(keys):
        score = scores_dict[key]
        s, r, o, t = [int(float(x)) for x in key.strip("[]").split(",")]
        sc = torch.as_tensor(score, dtype=torch.float64).view(-1).clone()
        v = sc[o].item()
        others = [x for x in truth[(s, r, t)] if x != o]
        if others:
            sc[torch.as_tensor(others)] = -float("inf")
        gt = int((sc > v).sum()); eq = int((sc == v).sum()) - 1
        ranks.append(1.0 + gt + 0.5 * eq)
    rk = np.array(ranks)
    out = dict(n=int(len(rk)), mrr=float(np.mean(1 / rk)), h1=float(np.mean(rk <= 1)), h3=float(np.mean(rk <= 3)),
               h10=float(np.mean(rk <= 10)), tied_share=float(np.mean(rk != np.floor(rk))))
    with open(path, "w") as f:
        json.dump(out, f)
    np.save(path.replace(".json", "_ranks.npy"), rk)
    return out
"""
    with open(os.path.join(REPO, "src", "our_eval.py"), "w") as _f:
        _f.write(OUR_EVAL)
    _tp = os.path.join(REPO, "src", "test.py")
    _src = open(_tp).read()
    _a = "mrr = mrr_and_friends[1]\n"
    if "our_eval" not in _src:
        if _src.count(_a) != 1:
            raise RuntimeError("test.py: the line after which our ranking is inserted was not found exactly once")
        _src = _src.replace(_a, _a + "import our_eval, os as _os\n"
                            "print('THEIRS', json.dumps(dict(mrr=float(mrr_and_friends[1]), mr=float(mrr_and_friends[0]))))\n"
                            "print('OURS', json.dumps(our_eval.dump(scores_dict_for_test, test_data, _os.environ['RC_OUT'])))\n")
        open(_tp, "w").write(_src)
    _wp = os.path.join(REPO, "src", "write_baseline_rules.py")
    _w = open(_wp).read()
    _old = "names = ['ICEWS14', 'ICEWS18', 'YAGO', 'WIKI', 'GDELT'] #add new datasets here."
    if _old in _w:
        open(_wp, "w").write(_w.replace(_old, "import os as _os\nnames = _os.environ['RC_DS'].split(',') #add new datasets here."))
    elif "RC_DS" not in _w:
        raise RuntimeError("write_baseline_rules.py: dataset list line not found")
    return


@app.cell
def _(DATASETS, NCPU, REPO, STORE, json, log, os, shutil, subprocess, sys, time):
    # ---- RUN: rules -> parameter selection on valid -> test, per dataset; finished steps are skipped ----------------------
    def _run(args, ds, step):
        env = dict(os.environ, RC_DS=ds, RC_OUT=os.path.join(REPO, f"ours_{ds}.json"), PYTHONUNBUFFERED="1")
        t0 = time.time()
        p = subprocess.run([sys.executable] + args, cwd=REPO, env=env, capture_output=True, text=True)
        lp = f"logs/{ds}_{step}.log"
        STORE.write_bytes(lp, (p.stdout + "\n--- stderr ---\n" + p.stderr).encode())
        if p.returncode != 0:
            raise RuntimeError(f"{ds} {step} failed (exit {p.returncode}); last output:\n{(p.stdout + p.stderr)[-4000:]}")
        log(f"  {ds}: {step} done in {(time.time() - t0) / 60:.1f} min")
        return p.stdout, (time.time() - t0) / 60

    DONE = {}
    _have = STORE.files("results")
    for _ds in DATASETS:
        if f"results/recurrency_{_ds}.json" in _have:
            log(f"{_ds}: already done, skipped"); DONE[_ds] = True; continue
        _cfg_rel = f"configs/{_ds}0.0configs.json"
        _times = {}
        _, _times["rules_min"] = _run(["src/write_baseline_rules.py"], _ds, "rules")
        if f"state/{_cfg_rel}" in STORE.files("state"):
            os.makedirs(os.path.join(REPO, "configs"), exist_ok=True)
            shutil.copyfile(STORE.get(f"state/{_cfg_rel}"), os.path.join(REPO, _cfg_rel))
            log(f"  {_ds}: learned parameters from an earlier session read from the bucket")
        else:
            _, _times["selection_min"] = _run(["src/parameter_selection.py", "-d", _ds, "-r", "1_r.json", "-p", str(NCPU)], _ds, "parameter_selection")
            STORE.write_bytes(f"state/{_cfg_rel}", open(os.path.join(REPO, _cfg_rel), "rb").read())
        _out, _times["test_min"] = _run(["src/test.py", "-d", _ds, "-psi", "y", "-b", "y", "-p", str(NCPU)], _ds, "test")
        _th = json.loads([l for l in _out.splitlines() if l.startswith("THEIRS ")][-1][7:])
        _ou = json.loads([l for l in _out.splitlines() if l.startswith("OURS ")][-1][5:])
        _res = dict(dataset=_ds, theirs=_th, ours=_ou, times=_times, commit="5f196393cf1bd7b8faa13a81ceaf1e7957319785",
                    method="psi+xi combined, lambda and alpha learned per relation on valid (their run.sh A.1)")
        STORE.write_bytes(f"results/recurrency_{_ds}.json", json.dumps(_res, indent=1).encode())
        log(f"{_ds}: test MRR theirs {100 * _th['mrr']:.2f}, ours (ties half) {100 * _ou['mrr']:.2f}")
        DONE[_ds] = True
    return (DONE,)


@app.cell
def _(DATASETS, DONE, LOGF, STORE, json, mo, os):
    # ---- REPORT ---------------------------------------------------------------------------------------------------------
    PUB = {"ICEWS14": 37.4, "ICEWS18": 28.7, "YAGO": 90.9, "WIKI": 81.4}   # their README, updated table (combined)
    OURS = {"ICEWS14": "47.61 ± 0.14", "ICEWS18": "35.23 ± 0.03", "ICEWS05-15": "53.27 ± 0.09", "YAGO": "92.09 ± 0.04", "WIKI": "83.48 ± 0.12"}
    _rows = ["| dataset | Recurrency, their ranking | Recurrency, ties counted half | Hits@1/3/10 (ties half) | their README | closure learner (4 seeds) | minutes |",
             "|---|---|---|---|---|---|---|"]
    for _ds in DATASETS:
        _p = STORE.lpath(f"results/recurrency_{_ds}.json")
        if not os.path.exists(_p):
            STORE.get(f"results/recurrency_{_ds}.json")
        _r = json.load(open(_p))
        _rows.append(f"| {_ds} | {100 * _r['theirs']['mrr']:.2f} | {100 * _r['ours']['mrr']:.2f} | "
                     f"{100 * _r['ours']['h1']:.1f} / {100 * _r['ours']['h3']:.1f} / {100 * _r['ours']['h10']:.1f} | "
                     f"{PUB.get(_ds, '-')} | {OURS.get(_ds, '-')} | {sum(_r['times'].values()):.0f} |")
    REPORT = "# Recurrency baseline rerun (test, time-aware filtered MRR x100)\n\n" + "\n".join(_rows) + "\n"
    STORE.write_bytes("reports/REPORT.md", REPORT.encode())
    STORE.write_bytes("logs/run.log", open(LOGF, "rb").read())
    mo.md(REPORT)
    return


if __name__ == "__main__":
    app.run()
'''
assert "'''" not in NB.replace("r'''", "").replace("'''\n", "")  # sanity
out = NB.replace("__TOKEN__", TOKEN)
open(os.path.join(NB_DIR, "recurrency_baseline_molab.py"), "w").write(out)
print("built")
