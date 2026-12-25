"""Builds one TiRGN reproduction notebook (one seed, one group of datasets) from the delivered CognTKE notebook's
infrastructure (bucket, claims, exact-resume checkpoints; proven on molab) plus lib_tirgn.py.
Usage: python3 build_tirgn_nb.py SEED GROUP   GROUP in {small, i18, i0515}"""
import os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = "notebooks"
SEED, GROUP = int(sys.argv[1]), sys.argv[2]
GROUPS = {"small": ["ICEWS14", "YAGO", "WIKI"], "i18": ["ICEWS18"], "i0515": ["ICEWS05-15"]}
TIMES = {"small": "about 4 to 7 hours (ICEWS14 about 3 to 5 h, YAGO and WIKI about 1 h together)",
         "i18": "about 22 to 30 hours", "i0515": "about 20 to 28 hours"}
DS = GROUPS[GROUP]
PREFIX = f"tirgn_{GROUP}_seed{SEED}"
nb = open(os.path.join(NB_DIR, "cogntke_0515_seed0_molab.py")).read()
LIB = open(os.path.join(HERE, "lib_tirgn.py")).read()
assert "'''" not in LIB


def rep(a, b, n=1):
    global nb
    c = nb.count(a)
    assert c == n, (c, a[:100])
    nb = nb.replace(a, b)


# 1. library: append the TiRGN runner to LIB_SRC
rep("    return H, summ\n'''\n    import types as _types\n", "    return H, summ\n" + LIB + "'''\n    import types as _types\n")
# 2. header
i = nb.index("@app.cell(hide_code=True)\ndef _(mo):")
j = nb.index("@app.cell\ndef _():\n    # ---- SETUP ---")
HEAD = f'''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TiRGN reproduction, seed {SEED}: {", ".join(DS)}

    **What runs:** TiRGN (Li et al., IJCAI 2022) from the authors' own code at a pinned commit
    (github.com/Liyyy2122/TiRGN, {"4b74c98"}), with the command its README gives for each dataset, on the RE-GCN
    splits that every method in our tables uses (TiRGN ships them byte-identical; our ICEWS14 is their folder
    `ICEWS14s`, run with their ICEWS14 command). Their `main.py` trains for its default 500 epochs (no early stop),
    validates after every epoch from epoch 1, keeps the epoch with the best RAW validation MRR (their rule) and tests it
    with ground-truth history, as in their paper.

    **Unchanged:** their model, layers, loss, scores, argument defaults (read from their `main.py`) and ranking.
    **Adapters (logged, no effect on results):** a plain-PyTorch stand-in for the few DGL calls (the same one matched
    native DGL 2.1.0 to 1e-5 on FreqDiff); their per-time history files (`get_history.py`) computed in memory with the
    same 0/1 content (checked against their script's logic in preflight); `main.py`'s loop as a function with exact
    resume; seeds for python, numpy and torch (their code sets none).

    **Two numbers per run:** their time-aware filtered MRR (ties broken by sort order) and the same scores with ties
    counted half (our rule for every method), plus Hits@1/3/10, every epoch's validation, and a dump of the 100
    best-scored entities of every test question (`arrays/`).

    **Time.** {TIMES[GROUP]} on molab's GPU, calibrated from the measured molab epoch times of FreqDiff, which uses the
    same RE-GCN graph encoder (ICEWS14 22 s, ICEWS18 3.0 min, ICEWS05-15 2.6 min per epoch); TiRGN runs 500 epochs.
    The log prints the real minutes of every epoch. Needs the GPU (their code calls `.cuda()`).

    This notebook is fully independent (its own bucket folder `{PREFIX}/`), so it can run on its own machine at the same
    time as the other seeds and groups. Checkpoints go to the bucket every 10 minutes (model, optimiser, every random
    state, position inside the epoch), so a crash resumes exactly; finished datasets are skipped. No retries: if
    anything fails, the notebook stops at once with the full error.

    **Results.** `hf://buckets/<bucket>/{PREFIX}/`: `results/*.json`, `arrays/*.npz`, `reports/REPORT.md`, `logs/`.
    """)
    return


'''
nb = nb[:i] + HEAD + nb[j:]
# 3. config
rep("""    CFG = dict(datasets=['ICEWS05-15'], seed=0, prefix="cogntke_0515_seed0")
    FD = dict(n_epochs=20, every_min=10)   # CognTKE: the README command's 20 epochs
    if SMOKE:
        CFG.update(datasets=["ICEWS14"], prefix="cogntke_0515_seed0_smoke")
        FD.update(n_epochs=1, every_min=float(os.environ.get("EV_CKPT_MIN", "10")))""",
    f"""    CFG = dict(datasets={DS!r}, seed={SEED}, prefix="{PREFIX}")
    FD = dict(n_epochs=None, every_min=10)   # None = their main.py default (500 epochs)
    if SMOKE:
        CFG.update(datasets=os.environ.get("EV_SMOKE_DS", "YAGO").split(","), prefix="{PREFIX}_smoke")
        FD.update(n_epochs=int(os.environ.get("EV_SMOKE_EPOCHS", "2")), every_min=float(os.environ.get("EV_CKPT_MIN", "10")))""")
# 4. code cell
rep("""    # ---- CODE: the authors' CognTKE repository (data included), with the logged port fix ---------------------------
    FD_REPO = ev.fetch_cogn(WORK, ev.log)
    SHIMS = ev.write_cogn_shims(WORK)""",
    """    # ---- CODE: the authors' TiRGN repository at the pinned commit (data included) and the DGL stand-in ---------------
    FD_REPO = ev.fetch_tirgn(WORK, ev.log)
    SHIMS = ev.write_tirgn_shims(WORK, ev.FD_SHIMS)""")
# 5. preflight
rep("""@app.cell
def _(CFG, FD_REPO, SHIMS, ev):
    # ---- PREFLIGHT: every file CognTKE reads, its imports, the model class and the data loader, before training ------
    for _name in CFG["datasets"]:
        ev.cogn_preflight(FD_REPO, SHIMS, _name, ev.log)
    PREFLIGHT_OK = True""",
    """@app.cell
def _(CFG, DEVICE, FD_REPO, SHIMS, SMOKE, ev):
    # ---- PREFLIGHT: code, data, their parser, the model, one training step, history = get_history.py; before training --
    import torch as _torch
    if DEVICE != "cuda":
        if not SMOKE:
            raise RuntimeError("TiRGN needs the GPU (the authors' layers call .cuda()). Attach a GPU and run again.")
        _torch.Tensor.cuda = lambda self, *a, **k: self   # offline CPU test hook only
    for _name in CFG["datasets"]:
        ev.tirgn_preflight(FD_REPO, SHIMS, _name, ev.log, device=DEVICE)
    PREFLIGHT_OK = True""")
# 6. run cell body: replace _cogn
i = nb.index("    def _cogn(name, seed):")
j = nb.index("    _units = [(_n, CFG[\"seed\"]) for _n in CFG[\"datasets\"]]")
RUN = '''    def _cogn(name, seed):
        _t0 = time.time()
        _ck = ev.PhaseCkpt(STORE, f"tirgn_{name}_seed{seed}", dict(tirgn=ev.TIRGN_COMMIT, seed=seed, n_epochs=FD["n_epochs"]),
                           every_min=FD["every_min"], log=ev.log)
        _summ, _dump = ev.run_tirgn(FD_REPO, SHIMS, name, seed, ev.log, _ck, DEVICE, n_epochs=FD["n_epochs"], dump_k=100)
        import io as _io
        _rel = f"arrays/tirgn_{name}_seed{seed}_best.npz"
        _buf = _io.BytesIO()
        ev.np.savez_compressed(_buf, epoch=ev.np.int64(_summ["best_epoch"]), **{f"test_{_k}": _v for _k, _v in _dump.items()})
        ev.atomic_write_bytes(STORE._lpath(_rel), _buf.getvalue())
        if not STORE.put(_rel):
            raise RuntimeError(f"upload of the score dump {_rel} failed")
        _res = dict(_summ, dataset=name, seed=seed, host=HOST, commit=ev.TIRGN_COMMIT, wall_h=(time.time() - _t0) / 3600,
                    score_dump=_rel)
        if not STORE.write_json(f"results/tirgn_{name}_seed{seed}.json", _res):
            raise RuntimeError("upload of the result failed")
        ev.log(f"tirgn_{name}_seed{seed}: test MRR {100 * _res['test']['filt_mrr']:.2f} (their ranking), "
               f"{100 * _res['test']['half_mrr']:.2f} (ties half), best epoch {_res['best_epoch']} ({_res['wall_h']:.1f} h this session)")

'''
nb = nb[:i] + RUN + nb[j:]
rep("def _(CFG, CLAIMS, FD, FD_REPO, HOST, PREFLIGHT_OK, SHIMS, STORE, ev):",
    "def _(CFG, CLAIMS, DEVICE, FD, FD_REPO, HOST, PREFLIGHT_OK, SHIMS, STORE, ev):")
nb = nb.replace('_unit = f"cogntke_{_name}_seed{_seed}"', '_unit = f"tirgn_{_name}_seed{_seed}"')
# 7. report
i = nb.index("    # ---- REPORT ---")
j = nb.index("    REPORT = (f\"# CognTKE reproduction")
k = nb.index("\n", nb.index("+ \"\\n\".join(_rows) + \"\\n\")", j)) + 1
REP = '''    # ---- REPORT -----------------------------------------------------------------------------------------------------
    # Test time-aware filtered MRR x100. TiRGN paper values as listed in the FreqDiff/NADEx comparison tables.
    OURS = {"ICEWS14": "47.61 ± 0.14", "ICEWS18": "35.23 ± 0.03", "ICEWS05-15": "53.27 ± 0.09", "YAGO": "92.09 ± 0.04", "WIKI": "83.48 ± 0.12"}
    _rows = ["| dataset | TiRGN, their ranking | TiRGN, ties counted half | Hits@1/3/10 (ties half) | best epoch (of 500) | TiRGN paper | closure learner (4 seeds) |",
             "|---|---|---|---|---|---|---|"]
    for _n in CFG["datasets"]:
        _r = STORE.read_json(f"results/tirgn_{_n}_seed{CFG['seed']}.json")
        if _r:
            _t = _r["test"]
            _rows.append(f"| {_n} | {100 * _t['filt_mrr']:.2f} | {100 * _t['half_mrr']:.2f} | {100 * _t['half_h1']:.1f} / "
                         f"{100 * _t['half_h3']:.1f} / {100 * _t['half_h10']:.1f} | {_r['best_epoch']} | "
                         f"{ev.TIRGN_PAPER.get(_n, '-')} | {OURS.get(_n, '-')} |")
        else:
            _rows.append(f"| {_n} | not run yet | | | | {ev.TIRGN_PAPER.get(_n, '-')} | {OURS.get(_n, '-')} |")
    REPORT = (f"# TiRGN reproduction, seed {CFG['seed']} (test, time-aware filtered MRR x100)\\n\\n" + "\\n".join(_rows) + "\\n")
'''
nb = nb[:i] + REP + nb[k:]
rep("CognTKE reproduction with score dumps, seed 0: ICEWS05-15. Fully independent notebook.",
    f"TiRGN reproduction, seed {SEED}: {', '.join(DS)}. Fully independent notebook.")
assert "cogntke_0515_seed0" not in nb, [l for l in nb.splitlines() if "cogntke_0515_seed0" in l][:3]
out = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else os.path.join("not_in_paper/notebooks", f"tirgn_{GROUP}_seed{SEED}_molab.py")
open(out, "w").write(nb)
print("written", out, len(nb.splitlines()), "lines")
