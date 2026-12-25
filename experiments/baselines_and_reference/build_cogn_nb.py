"""Assembles one CognTKE reproduction notebook (one seed, ICEWS14/18/05-15) from the wide-notebook infrastructure
(bucket, claims, exact-resume checkpoints) and lib_cogn.py. Usage: python3 build_cogn_nb.py OUT SEED"""
import os, sys, json, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
OUT, SEED = sys.argv[1], int(sys.argv[2])
DATASETS = ["ICEWS14"]
PREFIX = f"cogntke_seed{SEED}"
TITLE = f"CognTKE reproduction, seed {SEED}: ICEWS14"

_tmp = tempfile.mktemp(suffix=".py", dir=HERE)
spec = dict(prefix=PREFIX, datasets=[], seeds=[], fd_datasets=DATASETS, fd_seeds=[SEED], title=TITLE, part="")
subprocess.run([sys.executable, os.path.join(HERE, "build_wide_nb.py"), _tmp, json.dumps(spec)], check=True,
               stdout=subprocess.DEVNULL)
nb = open(_tmp).read(); os.remove(_tmp)


def cut(text, start, end, new):
    i = text.index(start); j = text.index(end, i)
    assert text.count(start) == 1, start[:60]
    return text[:i] + new + text[j:]


# 1. library: the NADEx driver goes after the FreqDiff driver it builds on
lib = open(os.path.join(HERE, "lib_cogn.py")).read()
assert "'''" not in lib
_a = "'''\n    import types as _types\n    ev = _types.ModuleType(\"ev\")"
assert nb.count(_a) == 1
nb = nb.replace(_a, "\n" + lib + _a)

# 2. title and description
MD = '''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ''' + TITLE + '''

    **What runs:** CognTKE, from the authors' own code at a pinned commit, on ICEWS14 with seed ''' + str(SEED) + '''. The command is the one in the authors' README (3 layers, window 15, batch 128, half
    precision, 20 epochs). As in their code, the reported test number is the one at the epoch with the best validation
    MRR. The release ships the same splits we use, byte for byte.

    Two numbers are reported for every run: the authors' own ranking, which breaks ties by entity id, and the same
    scores ranked with ties counted as half (the rule we use for every method). Every entity outside the searched
    subgraph gets a score of exactly 0, so ties are common; the difference is measured, not assumed.

    Only ICEWS14: CognTKE builds each query's subgraph on the CPU (numpy/scipy), so a GPU does not speed that part up.
    Measured per batch of 128 queries, that step takes about 1.3 s on ICEWS14, 12 to 15 s on ICEWS18 and about 3 s on
    ICEWS05-15. With the README's 20 epochs, that is about 13 hours on ICEWS14, but about 22 days on ICEWS18 and 6 days
    on ICEWS05-15 for one seed.

    The release does not start as published (the README's model name does not exist in the code) and sets no seed.
    The notebook fixes that one line and seeds python, numpy and torch; nothing in the model, the training or the
    evaluation is changed.

    This notebook is fully independent (its own bucket folder), so it can run on its own machine at the same time as
    the other seeds. Each run saves checkpoints to the bucket while it trains, so a crash resumes exactly; finished
    runs are skipped. No retries: if anything fails, the notebook stops at once with the full error.

    **Results.** `hf://buckets/<bucket>/''' + PREFIX + '''/`: `results/*.json`, `reports/REPORT.md`, `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP'''
nb = cut(nb, "@app.cell(hide_code=True)\ndef _(mo):\n    mo.md(r\"\"\"\n    # ", "@app.cell\ndef _():\n    # ---- SETUP", "")
nb = nb.replace("@app.cell\ndef _():\n    # ---- SETUP", MD, 1)

# 3. config: only what NADEx needs
CONF = '''    CFG = dict(datasets=%s, seed=%d, prefix="%s")
    FD = dict(n_epochs=20, every_min=10)   # CognTKE: the README command's 20 epochs
    if SMOKE:
        CFG.update(datasets=["ICEWS14"], prefix="%s_smoke")
        FD.update(n_epochs=1, every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
''' % (DATASETS, SEED, PREFIX, PREFIX)
nb = cut(nb, "    CFG = dict(\n", "    return CFG, FD", CONF)

# 4. code: the authors' NADEx repository (no RE-GCN download: NADEx ships its own copy of the splits)
_a = """    RAW = ev.fetch_data(os.path.join(WORK, "data"), ev.download, ev.log)
    _fd_local = os.environ.get("EV_FD_REPO")    # offline test hook only (a local clone)
    FD_REPO = os.path.abspath(_fd_local) if _fd_local else ev.fetch_freqdiff(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    return FD_REPO, RAW, SHIMS"""
assert nb.count(_a) == 1
nb = nb.replace(_a, """    FD_REPO = ev.fetch_cogn(WORK, ev.log)
    SHIMS = ev.write_cogn_shims(WORK)
    return FD_REPO, SHIMS""")
nb = nb.replace("# ---- DATA AND CODE: RE-GCN splits (our learner) and the authors' FreqDiff repository",
                "# ---- CODE: the authors' CognTKE repository (data included), with the logged port fix")

RUN = open(os.path.join(HERE, 'cogn_run_cells.txt')).read()
nb = cut(nb, "@app.cell\ndef _(CFG, FD_REPO, SHIMS, ev):\n    # ---- PREFLIGHT", 'if __name__ == "__main__":', RUN)
nb = nb.replace("# " + TITLE + ". Fully independent notebook.", "# " + TITLE + ". Fully independent notebook.")
for bad in ("fetch_freqdiff(WORK", "freqdiff_preflight(", "RAW"):
    assert bad not in nb.split("LIB_SRC = r'''")[0] + nb.split("ev = _types.ModuleType")[1], bad
open(OUT, "w").write(nb)
print("written", OUT, len(nb.splitlines()), "lines")
