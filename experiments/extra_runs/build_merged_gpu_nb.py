"""One molab GPU notebook that runs 14 notebooks one after another.
Each child is the exact delivered notebook, embedded as a compressed blob, written to disk and run as its own Python
process (`python child.py`, the same script mode used in every local test). Separate processes mean the GPU and RAM
are fully released between children. Each child has its own work folder (AUD_WORK / EV_WORK), which is deleted after
the child succeeds to keep the disk small. Each child keeps its own bucket folder, its own checkpoints and its own
skip-finished logic, so re-running this notebook after any stop continues where it stopped.
Usage: python3 build_merged_gpu_nb.py   -> notebooks/all_gpu_runs_molab.py"""
import base64, io, os, re, zipfile
ROOT = "."
NB = f"{ROOT}/notebooks"
ORDER = (["dgl_parity_molab.py"]
         + [f"bestofk0515_nadex_seed{k}_molab.py" for k in (1, 2, 3)]
         + [f"bestofk0515_freqdiff_seed{k}_molab.py" for k in (1, 2, 3)]
         + [f"closure_tgb_smallpedia_seed{k}_molab.py" for k in (0, 1, 2, 3)]
         + [f"tirgn_small_seed{k}_es_molab.py" for k in (0, 1, 2)])
HOURS = {"dgl": "1-1.5 h", "nadex": "about 1.7 h", "freqdiff": "2-4 h", "tgb": "3-5 h", "tirgn": "4-7 h"}
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for f in ORDER:
        z.write(f"{NB}/{f}" if os.path.exists(f"{NB}/{f}") else f"{ROOT}/not_in_paper/notebooks/{f}", f)
blob = base64.b64encode(buf.getvalue()).decode()
lines = "\n".join(blob[i:i + 120] for i in range(0, len(blob), 120))

src = r'''import marimo

__generated_with = "0.16.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(r"""
    # Fourteen runs on one GPU machine: 14 notebooks in sequence

    Runs, one after another, the exact notebooks delivered separately (each unchanged):

    | # | notebook | time on a molab GPU |
    |---|---|---|
    | 1 | dgl_parity | 1-1.5 h |
    | 2-4 | bestofk0515_nadex seeds 1, 2, 3 | about 1.7 h each |
    | 5-7 | bestofk0515_freqdiff seeds 1, 2, 3 | 2-4 h each |
    | 8-11 | closure_tgb_smallpedia seeds 0, 1, 2, 3 | 3-5 h each |
    | 12-14 | tirgn_small seeds 0, 1, 2 (early stop: 20 epochs without a validation gain) | measured from the log |

    **Parts 1-8 are already finished in the bucket and skip in seconds.** Left: TGB seeds 1-3 (about 2.2 h each, measured) and TiRGN small with early stopping.

    **How to run.** Attach a GPU (RTX Pro 6000), run all cells top to bottom. No buttons, no settings.

    **How it works.** Each notebook is written to disk and run as its own process, so GPU memory and RAM are fully freed
    between them. Each one writes to its own bucket folder exactly as if run on its own, with its own checkpoints.

    **If the session stops**, open this notebook again and run it. Finished notebooks see their results in the bucket and
    skip in about a minute; the interrupted one resumes from its last checkpoint.

    **If one notebook fails**, the others still run; at the end this notebook raises an error with the full log of
    every failed one. Set HF_BUCKET and HF_TOKEN first (for example as Kaggle secrets copied into the environment), or a local folder.
    """)
    return


@app.cell
def _():
    import os, sys, io, base64, zipfile, subprocess, shutil, time, json, socket
    ROOT = os.path.abspath(os.environ.get("MERGED_WORK", "all_gpu_runs"))
    os.makedirs(ROOT, exist_ok=True)
    try:
        _gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        _gpu = ""
    if not _gpu and os.environ.get("MERGED_ALLOW_CPU") != "1":   # env: offline test hook only
        raise RuntimeError("No GPU is visible (nvidia-smi found none). Attach a GPU to this molab session and run again.")
    _du = shutil.disk_usage(ROOT)
    print(f"GPU: {_gpu or 'none (offline test)'} | free disk {_du.free / 1e9:.0f} GB | work {ROOT}", flush=True)
    if _du.free < 25e9:
        raise RuntimeError(f"Only {_du.free / 1e9:.0f} GB free disk; the largest child (DGL parity env + data) needs ~25 GB.")
    return ROOT, base64, io, json, os, shutil, subprocess, sys, time, zipfile


@app.cell
def _():
    ORDER = __ORDER__
    BLOB = """
__BLOB__
"""
    return BLOB, ORDER


@app.cell
def _(BLOB, ORDER, ROOT, base64, io, json, os, shutil, subprocess, sys, time, zipfile):
    _only = os.environ.get("MERGED_ONLY")             # env: offline test hook only
    _todo = [f for f in ORDER if not _only or f in _only.split(",")]
    _code = os.path.join(ROOT, "code")
    os.makedirs(_code, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode("".join(BLOB.split())))) as _z:
        assert sorted(_z.namelist()) == sorted(ORDER), _z.namelist()
        _z.extractall(_code)
    STATUS = {}
    _t_all = time.time()
    for _i, _f in enumerate(_todo, 1):
        _name = _f[:-len("_molab.py")]
        _wd = os.path.join(ROOT, "work_" + _name)
        os.makedirs(_wd, exist_ok=True)
        _log = os.path.join(ROOT, f"log_{_name}.txt")
        _env = dict(os.environ, AUD_WORK=_wd, EV_WORK=_wd, PYTHONUNBUFFERED="1")
        _t0 = time.time()
        print(f"\n===== [{_i}/{len(_todo)}] {_name}: start {time.strftime('%Y-%m-%d %H:%M:%S')} =====", flush=True)
        with open(_log, "a") as _lf:
            _p = subprocess.Popen([sys.executable, os.path.join(_code, _f)], cwd=_wd, env=_env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for _line in _p.stdout:
                _lf.write(_line)
                if "it/s]" not in _line and "s/it]" not in _line:   # keep progress bars out of the page
                    print(_line, end="", flush=True)
            _rc = _p.wait()
        _min = (time.time() - _t0) / 60
        STATUS[_name] = dict(rc=_rc, minutes=round(_min, 1), log=_log)
        print(f"===== [{_i}/{len(_todo)}] {_name}: {'OK' if _rc == 0 else f'FAILED (exit {_rc})'} after {_min:.0f} min =====",
              flush=True)
        if _rc == 0:
            shutil.rmtree(_wd, ignore_errors=True)      # results are in the bucket; free the disk
        with open(os.path.join(ROOT, "status.json"), "w") as _sf:
            json.dump(STATUS, _sf, indent=1)
    print(f"\nall done in {(time.time() - _t_all) / 3600:.1f} h", flush=True)
    _bad = {k: v for k, v in STATUS.items() if v["rc"] != 0}
    if _bad:
        _msg = []
        for _k, _v in _bad.items():
            with open(_v["log"]) as _lf:
                _tail = _lf.read()[-20000:]
            _msg.append(f"----- {_k} (exit {_v['rc']}), last part of {_v['log']} -----\n{_tail}")
        raise RuntimeError(f"{len(_bad)} of {len(STATUS)} notebooks failed: {', '.join(_bad)}. Re-run this notebook to "
                           "resume them (finished ones skip).\n\n" + "\n\n".join(_msg))
    return (STATUS,)


@app.cell
def _(STATUS):
    import marimo as _mo
    _rows = "\n".join(f"| {k} | {'OK' if v['rc'] == 0 else 'FAILED'} | {v['minutes']:.0f} |" for k, v in STATUS.items())
    _mo.md("| notebook | status | minutes |\n|---|---|---|\n" + _rows +
           "\n\nAll results are in the Hugging Face bucket, each in its own folder.")
    return


if __name__ == "__main__":
    app.run()
'''
src = src.replace("__ORDER__", repr(ORDER)).replace("__BLOB__", lines)
out = f"{NB}/all_gpu_runs_molab.py"
open(out, "w").write(src)
print("built", out, f"{len(src) / 1e6:.2f} MB")
