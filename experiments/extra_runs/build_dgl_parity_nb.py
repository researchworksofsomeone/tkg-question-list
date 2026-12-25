"""Builds notebooks/dgl_parity_molab.py (GPU check of the DGL / torch_scatter stand-in).
Same setup and library cells as notebooks/bestofk_freqdiff_molab.py; new bucket / run / report cells.
Usage: python3 build_dgl_parity_nb.py"""
import re
ROOT = "."
P = "dgl_parity"
s = open(f"{ROOT}/notebooks/bestofk_freqdiff_molab.py").read()
PAR = open(f"{ROOT}/experiments/extra_runs/dgl_parity.py").read()
assert "'''" not in PAR


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:90], s.count(a))
    s = s.replace(a, b)


i = s.index("    # Best-of-K audit of"); j = s.index('    """)', i)
s = s[:i] + f"""    # Graph-library parity on the GPU: our DGL / torch_scatter stand-in vs native DGL (FreqDiff test pass)

    **Why.** DGL has no build for the RTX Pro 6000 (Blackwell, sm_120), so every FreqDiff / NADEx / CognTKE / TiRGN
    run used our plain-PyTorch stand-in for DGL and torch_scatter. Earlier we checked it against native DGL on CPU
    only. This is the check on the GPU we actually used.

    **What runs.** Trained FreqDiff best-validation checkpoints from our reproduction (ICEWS14 seeds 2026, 1, 2, 3 and
    ICEWS18 seed 1, read from the bucket) are tested with the authors' own `--test` path three ways:
    1. stand-in on the **GPU** (this machine's torch), which is how every reported number was produced;
    2. stand-in on the CPU (same torch);
    3. **native DGL 2.4 + torch_scatter** on the CPU, in a separate conda environment (torch 2.3, the newest torch
       with a DGL build), installed here with micromamba.
    All diffusion noise is drawn from one fixed CPU generator and moved to the device, so the three runs see identical
    noise; dropout is off at test time. Differences can only come from the graph library or floating-point order.
    The notebook also tries native DGL on the GPU (DGL's CUDA build for torch 2.3) and records whether it can run on
    this card at all.

    **Reported.** Per checkpoint: test MRR of each run, the share of the {14742:,} / 99,090 questions whose filtered rank is
    identical between runs, and the largest reciprocal-rank difference. Measured locally (CPU): stand-in and native
    DGL give identical ranks on all 14,742 ICEWS14 questions (seed 1, MRR 43.95 both).

    **Time.** About 1 to 1.5 h: environment 5-10 min; ICEWS14 about 2-3 min per CPU run; ICEWS18 about 20-30 min
    per CPU run; GPU runs take seconds to minutes. Each finished run is saved to the bucket and skipped on a restart.

    **Results** in `hf://buckets/<bucket>/{P}/`: `arrays/`, `results/dgl_parity.json`, `reports/REPORT.md`, `logs/`.
""" + s[j:]
rep("# Best-of-K audit (GPU): what the authors' unused test-time selection rule would report.",
    "# Graph-library parity on the GPU: DGL stand-in vs native DGL on trained FreqDiff checkpoints.")
rep('prefix="bestofk_audit", local_dir=_ld)', f'prefix="{P}", local_dir=_ld)')
rep("/bestofk_audit: {'OK' if _ok else 'FAILED'}", f"/{P}: {{'OK' if _ok else 'FAILED'}}")
rep('    MODEL = "freqdiff"\n', '    MODEL = "freqdiff"\n    READ_FS = ev.Store(os.path.join(WORK, "ckread", "freqdiff_seeds"), None, None, prefix="freqdiff_seeds")\n', 1) if False else None
i = s.index("    READ = {}   # one read-only view"); j = s.index("    return LOG_REL, MODEL, READ, STORE", i)
s = s[:i] + ('    READ = {_top: ev.Store(os.path.join(WORK, "ckread", _top), HF_BUCKET, HF_TOKEN, prefix=_top, local_dir=_ld)\n'
             '            for _top in ("freqdiff_seeds", "closure_experts")}\n') + s[j:]
i = s.index("    # ---- PREFLIGHT: every checkpoint present"); i = s.rfind("@app.cell", 0, i)
j = s.index("if __name__ == \"__main__\":")
NEW = f'''@app.cell
def _(READ, STORE, WORK, au, ev, os, sys):
    # ---- PREFLIGHT: checkpoints, code, the native-DGL environment ------------------------------------------------------
    import subprocess as sp_par
    CKPTS = [("ICEWS14", 2026, "closure_experts", "ckpt/ICEWS14_1e619462/fd_best.pkl")] + [
        ("ICEWS14", _k, "freqdiff_seeds", f"ckpt/ICEWS14_seed{{_k}}_{{_h}}/fd_best.pkl")
        for _k, _h in ((1, "d929cfff"), (2, "6b290580"), (3, "610d1feb"))] + [
        ("ICEWS18", 1, "freqdiff_seeds", "ckpt/ICEWS18_seed1_d929cfff/fd_best.pkl")]
    _only = os.environ.get("PAR_ONLY")   # offline test hook only, e.g. "ICEWS14:1"
    if _only:
        CKPTS = [c for c in CKPTS if f"{{c[0]}}:{{c[1]}}" in _only.split(",")]
    for _ds, _seed, _top, _rel in CKPTS:
        if not READ[_top].get(_rel):
            raise FileNotFoundError(f"checkpoint {{_top}}/{{_rel}} could not be downloaded")
    _repo_env = os.environ.get("AUD_FD_REPO")   # offline test hook only
    REPO = os.path.abspath(_repo_env) if _repo_env else ev.fetch_freqdiff(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    au.check_patches(ev, REPO, "freqdiff")
    for _ds in sorted({{c[0] for c in CKPTS}}):
        ev._prepare_data(REPO, _ds, ev.log)
    CODE = os.path.join(WORK, "code")
    with open(os.path.join(CODE, "dgl_parity.py"), "w") as _f:
        _f.write(PARITY_SRC)
    # native DGL: micromamba (GitHub release) -> conda env with torch 2.3 CPU, DGL 2.4 and torch_scatter
    MM = os.environ.get("PAR_MICROMAMBA") or os.path.join(WORK, "mm", "bin", "micromamba")   # env: offline test hook
    if not os.path.exists(MM):
        os.makedirs(os.path.join(WORK, "mm"), exist_ok=True)
        _t = ev.download("https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2",
                         os.path.join(WORK, "mm", "mm.tar.bz2"), expect_min_bytes=1_000_000)
        sp_par.run(["tar", "xjf", _t, "-C", os.path.join(WORK, "mm"), "bin/micromamba"], check=True)
    ENV_CPU = os.environ.get("PAR_ENV_CPU") or os.path.join(WORK, "dglenv_cpu")              # env: offline test hook
    _menv = dict(os.environ, MAMBA_ROOT_PREFIX=os.path.join(WORK, "mm", "root"))
    _probe = [MM, "run", "-p", ENV_CPU, "python", "-c",
              "import torch, dgl, torch_scatter; print(torch.__version__, dgl.__version__, torch_scatter.__version__)"]
    _r = sp_par.run(_probe, capture_output=True, text=True, env=_menv)
    if _r.returncode != 0:
        ev.log("    creating the native-DGL CPU environment (torch 2.3, DGL 2.4, torch_scatter)")
        _c = sp_par.run([MM, "create", "-y", "-p", ENV_CPU, "-c", "dglteam/label/th23_cpu", "-c", "pytorch", "-c", "conda-forge",
                      "python=3.11", "pytorch=2.3.0", "cpuonly", "dgl=2.4.0", "pytorch_scatter", "numpy", "scipy", "pandas",
                      "tqdm", "pydantic", "pyyaml", "psutil"], capture_output=True, text=True, env=_menv)
        if _c.returncode != 0:
            raise RuntimeError("micromamba could not create the native-DGL environment:\\n" + _c.stdout[-3000:] + _c.stderr[-3000:])
        _r = sp_par.run(_probe, capture_output=True, text=True, env=_menv)
        if _r.returncode != 0:
            raise RuntimeError("native DGL does not import:\\n" + _r.stdout + _r.stderr)
    NATIVE_VERSIONS = _r.stdout.strip().splitlines()[-1]
    ev.log(f"preflight OK: {{len(CKPTS)}} checkpoints, FreqDiff at {{REPO}}, native env: torch / dgl / torch_scatter = {{NATIVE_VERSIONS}}")
    return CKPTS, CODE, ENV_CPU, MM, NATIVE_VERSIONS, REPO, SHIMS, sp_par


@app.cell
def _(CKPTS, CODE, ENV_CPU, LOG_REL, MM, READ, REPO, SHIMS, STORE, WORK, ev, np, os, sp_par, sys, torch):
    # ---- RUN: three test passes per checkpoint (stand-in GPU, stand-in CPU, native DGL CPU), each in its own process -----
    _menv = dict(os.environ, MAMBA_ROOT_PREFIX=os.path.join(WORK, "mm", "root"))
    _gpu_ok = torch.cuda.is_available()
    RUNS = {{}}
    for _ds, _seed, _top, _rel in CKPTS:
        _ck = READ[_top]._lpath(_rel)
        for _mode, _dev in (("shim", "cuda"), ("shim", "cpu"), ("native", "cpu")):
            if _dev == "cuda" and not _gpu_ok:
                ev.log(f"    {{_ds}} seed {{_seed}} {{_mode}}/{{_dev}}: skipped (no GPU; offline test only)"); continue
            _key = f"{{_ds}}_seed{{_seed}}_{{_mode}}_{{_dev}}"
            _arel = f"arrays/{{_key}}.npz"
            if not STORE.get(_arel):
                _out = STORE._lpath(_arel); os.makedirs(os.path.dirname(_out), exist_ok=True)
                _cmd = ([sys.executable] if _mode == "shim" else [MM, "run", "-p", ENV_CPU, "python"]) + [
                    os.path.join(CODE, "dgl_parity.py"), _mode, _dev, CODE, REPO, SHIMS, _ck, _out + ".tmp.npz", _ds, str(_seed)]
                ev.log(f"    {{_key}}: running")
                _r = sp_par.run(_cmd, capture_output=True, text=True, env=_menv)
                _logrel = f"logs/{{_key}}.txt"
                _lp = STORE._lpath(_logrel); os.makedirs(os.path.dirname(_lp), exist_ok=True)
                with open(_lp, "w") as _f:
                    _f.write(_r.stdout[-200000:] + "\\n--- stderr ---\\n" + _r.stderr[-200000:])
                STORE.put(_logrel)
                if _r.returncode != 0 or "PARITY_DONE" not in _r.stdout:
                    raise RuntimeError(f"{{_key}} failed (log {{_logrel}}):\\n" + _r.stderr[-4000:])
                os.replace(_out + ".tmp.npz", _out)
                if not STORE.put(_arel):
                    raise RuntimeError(f"upload of {{_arel}} failed")
            with np.load(STORE._lpath(_arel)) as _z:
                RUNS[_key] = dict(FR=_z["FR"].astype(np.float64), info=str(_z["info"]), seconds=float(_z["seconds"]))
            ev.log(f"    {{_key}}: test MRR {{100 * np.mean(1 / RUNS[_key]['FR']):.4f}} ({{RUNS[_key]['seconds'] / 60:.1f}} min)")
        STORE.put(LOG_REL)
    # native DGL on the GPU: does DGL's CUDA build for torch 2.3 run on this card at all? (recorded, never required)
    GPU_NATIVE = "not tried (no GPU)"
    if _gpu_ok and not STORE.read_json("results/native_gpu_probe.json"):
        _envg = os.path.join(WORK, "dglenv_cu121")
        _c = sp_par.run([MM, "create", "-y", "-p", _envg, "-c", "dglteam/label/th23_cu121", "-c", "pytorch", "-c", "nvidia",
                      "-c", "conda-forge", "python=3.11", "pytorch=2.3.0", "pytorch-cuda=12.1", "dgl=2.4.0.th23.cu121"],
                     capture_output=True, text=True, env=_menv)
        if _c.returncode != 0:
            GPU_NATIVE = "environment could not be created: " + (_c.stderr or _c.stdout)[-600:]
        else:
            _t = ("import torch, dgl; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); "
                  "g = dgl.graph(([0, 1], [1, 2])).to('cuda'); g.ndata['h'] = torch.ones(3, 4, device='cuda'); "
                  "import dgl.function as fn; g.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h')); print('OK', g.ndata['h'].sum().item())")
            _r = sp_par.run([MM, "run", "-p", _envg, "python", "-c", _t], capture_output=True, text=True, env=_menv)
            GPU_NATIVE = ("runs: " + _r.stdout.strip()) if _r.returncode == 0 and "OK" in _r.stdout else (
                "fails on this card: " + (_r.stderr or _r.stdout).strip()[-600:])
        STORE.write_json("results/native_gpu_probe.json", dict(result=GPU_NATIVE))
    elif _gpu_ok:
        GPU_NATIVE = STORE.read_json("results/native_gpu_probe.json")["result"]
    ev.log(f"    native DGL on this GPU: {{GPU_NATIVE[:300]}}")
    return GPU_NATIVE, RUNS


@app.cell
def _(CKPTS, GPU_NATIVE, LOG_REL, NATIVE_VERSIONS, RUNS, STORE, ev, mo, np, os, torch):
    # ---- REPORT --------------------------------------------------------------------------------------------------------
    _L = ["# DGL stand-in vs native DGL (FreqDiff test pass, identical noise)", "",
          f"GPU: {{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}} | torch {{torch.__version__}} | "
          f"native env (torch / DGL / torch_scatter): {{NATIVE_VERSIONS}}", "",
          "| checkpoint | MRR stand-in GPU | MRR stand-in CPU | MRR native DGL CPU | identical ranks GPU vs native | "
          "identical ranks CPU stand-in vs native | max RR diff GPU vs native |", "|---|---|---|---|---|---|---|"]
    _res = {{}}
    for _ds, _seed, _t, _r in CKPTS:
        _k = f"{{_ds}}_seed{{_seed}}"
        _g, _c, _n = (RUNS.get(f"{{_k}}_{{m}}") for m in ("shim_cuda", "shim_cpu", "native_cpu"))
        _m = lambda x: f"{{100 * np.mean(1 / x['FR']):.4f}}" if x else "-"
        _same = lambda a, b: f"{{100 * np.mean(a['FR'] == b['FR']):.2f}}%" if a and b else "-"
        _mx = f"{{np.max(np.abs(1 / _g['FR'] - 1 / _n['FR'])):.4f}}" if _g and _n else "-"
        _L.append(f"| {{_k}} | {{_m(_g)}} | {{_m(_c)}} | {{_m(_n)}} | {{_same(_g, _n)}} | {{_same(_c, _n)}} | {{_mx}} |")
        _res[_k] = {{m: (100 * float(np.mean(1 / x["FR"])) if x else None) for m, x in (("shim_cuda", _g), ("shim_cpu", _c), ("native_cpu", _n))}}
        _res[_k]["identical_gpu_native"] = float(np.mean(_g["FR"] == _n["FR"])) if _g and _n else None
        _res[_k]["identical_cpu_native"] = float(np.mean(_c["FR"] == _n["FR"])) if _c and _n else None
    _L += ["", f"Native DGL on this GPU: {{GPU_NATIVE}}", ""]
    REPORT = "\\n".join(_L) + "\\n"
    STORE.write_json("results/dgl_parity.json", dict(results=_res, native_versions=NATIVE_VERSIONS, native_gpu=GPU_NATIVE))
    _p = STORE._lpath("reports/REPORT.md")
    os.makedirs(os.path.dirname(_p), exist_ok=True)
    with open(_p, "w") as _f:
        _f.write(REPORT)
    if not STORE.put("reports/REPORT.md"):
        raise RuntimeError("upload of the report failed")
    STORE.put(LOG_REL)
    mo.md(REPORT)
    return


'''
s = s[:i] + NEW + s[j:]
# the parity script travels inside the library cell, next to EV_SRC / AU_SRC
rep("    _dir = os.path.join(WORK, \"code\")\n", f"    PARITY_SRC = r\'\'\'{PAR}\'\'\'\n    _dir = os.path.join(WORK, \"code\")\n")
rep("    return au, ev\n", "    return PARITY_SRC, au, ev\n")
s = s.replace("def _(READ, STORE, WORK, au, ev, os, sys):", "def _(PARITY_SRC, READ, STORE, WORK, au, ev, os, sys):")
rep('ev.log(f"report and zip uploaded', 'ev.log(f"report and zip uploaded', 0) if False else None
out = f"{ROOT}/notebooks/{P}_molab.py"
open(out, "w").write(s)
print("built", out)
