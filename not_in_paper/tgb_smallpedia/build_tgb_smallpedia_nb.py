"""Closure learner on TGB 2.0 tkgl-smallpedia (a modern large-scale benchmark).
Built from notebooks/closure_ablation_seed{k}_molab.py: identical final configuration and all ablation arms; the only
changes are the dataset (TGB 2.0 tkgl-smallpedia, converted to the same int format with TGB's own chronological split:
timestamps <= 70% quantile train, <= 85% valid, rest test, quantiles over the edge list with inverse edges as TGB does)
and the bucket folder. TGB evaluates smallpedia 1-vs-all with time-aware filtering in both directions, ties averaged,
which is exactly our protocol, so the numbers compare with the TGB 2.0 leaderboard.
Usage: python3 build_tgb_smallpedia_nb.py SEED"""
import re, sys
ROOT = "."
S = int(sys.argv[1]); P = "closure_tgb_smallpedia"
s = open(f"{ROOT}/notebooks/closure_ablation_seed{S}_molab.py").read()


def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:90], s.count(a))
    s = s.replace(a, b)


rep('    "WIKI": ("regcn", "data/WIKI", "ids"),\n}',
    '    "WIKI": ("regcn", "data/WIKI", "ids"),\n    "SMALLPEDIA": ("tgb", "data/SMALLPEDIA", "ids"),   # TGB 2.0 tkgl-smallpedia, converted by the notebook\n}')
rep('        datasets=["ICEWS14", "YAGO", "WIKI", "ICEWS05-15", "ICEWS18", "GDELT"], seeds=[%d],\n        prefix="closure_ablation",\n' % S,
    '        datasets=["SMALLPEDIA"], seeds=[%d],\n        prefix="%s",\n' % (S, P))
rep('prefix="closure_ablation_smoke"', f'prefix="{P}_smoke"')
rep('os.environ.get("EV_SMOKE_DATASETS", "ICEWS14")', 'os.environ.get("EV_SMOKE_DATASETS", "SMALLPEDIA")')
i = s.index("    EARLIER = {"); j = s.index("\n    _seed = CFG", i)
s = s[:i] + ("    EARLIER = {}   # TGB 2.0 test MRR x100 for comparison (leaderboard / papers): CEN 61.2, RecurrencyBaseline 60.5,\n"
             "    # TLogic 59.5, RE-GCN 59.4 (TGB 2.0 paper, Table 4); EdgeReMIND 61.36 (Pollard 2026, 5 seeds)") + s[j:]
# ---- memory: score each time step in chunks of questions (smallpedia test years hold ~11k questions over 47k
# entities, so one dense graph-score block per step would be ~2 GB and the candidate features several GB more).
# The witness state only changes at M.add_time(t), after the whole step, so chunking gives the same output.
_i = s.index("def run_dataset_abl(")
_a = s.index("        pend = []\n        todo = byt.get(t, [])\n", _i)
_b = s.index("        M.add_time(t)\n", _a)
_blk = s[_a:_b].replace("        pend = []\n        todo = byt.get(t, [])\n", "", 1)
_blk = "".join(("    " + ln if ln.strip() else ln) for ln in _blk.splitlines(True))
_new = ("        todo_all = byt.get(t, [])\n"
        "        for c0 in range(0, max(1, len(todo_all)), STEP_CHUNK):\n"
        "            todo = todo_all[c0:c0 + STEP_CHUNK]\n"
        "            pend = []\n" + _blk)
s = s[:_a] + _new + s[_b:]
_i = s.index("def run_dataset_abl(")
_a = s.index("        if progress_every and t % progress_every == 0:\n", _i)
s = s[:_a] + "        if progress_every and (t % progress_every == 0 or t >= tfirst):   # every scored year is logged\n" + s[_a + len("        if progress_every and t % progress_every == 0:\n"):]
rep("def run_dataset_abl(", "STEP_CHUNK = 2048   # questions scored together inside one time step (memory bound; output unchanged)\n\n\ndef run_dataset_abl(")

rep("# Final-configuration ablation, seed {_seed} (test", "# TGB 2.0 tkgl-smallpedia, seed {_seed} (test")
DATA = '''    # ---- DATA AND CODE: RE-GCN archive (library default) + TGB 2.0 tkgl-smallpedia, converted with TGB's own split ----
    RAW = ev.fetch_data(os.path.join(WORK, "data"), ev.download, ev.log)
    _dst = os.path.join(RAW, "data", "SMALLPEDIA")
    if not os.path.exists(os.path.join(_dst, "test.txt")):
        import zipfile, csv, io as _io
        _csv = None
        _official = "https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/tkgl-smallpedia.zip"
        _mirror = "https://huggingface.co/datasets/andrewsleader/TGB/resolve/main/tkgl-smallpedia/tkgl-smallpedia_edgelist.csv"
        try:
            _z = ev.download(_official, os.path.join(WORK, "data", "tkgl-smallpedia.zip"), expect_min_bytes=1_000_000)
            with zipfile.ZipFile(_z) as _zf:
                _name = [n for n in _zf.namelist() if n.endswith("_edgelist.csv")][0]
                _csv = _zf.read(_name).decode()
            _src = "official TGB zip"
        except Exception as _e:  # noqa: BLE001
            ev.log(f"    official TGB download failed ({type(_e).__name__}: {_e}); using the Hugging Face mirror")
            _p = ev.download(_mirror, os.path.join(WORK, "data", "tkgl-smallpedia_edgelist.csv"), expect_min_bytes=1_000_000)
            with open(_p) as _f:
                _csv = _f.read()
            _src = "Hugging Face mirror of the TGB edge list"
        _rows = list(csv.reader(_io.StringIO(_csv)))
        assert _rows[0][:4] == ["ts", "head", "tail", "relation_type"], _rows[0]
        _rows = _rows[1:]
        if len(_rows) != 550376:
            raise RuntimeError(f"tkgl-smallpedia has {len(_rows)} edges, TGB 2.0 reports 550,376")
        _E, _R = {}, {}
        _q = np.array([[_E.setdefault(h, len(_E)) if True else 0, _R.setdefault(r, len(_R)), _E.setdefault(t, len(_E)), int(ts)]
                       for ts, h, t, r in _rows], np.int64)
        _ts2 = np.concatenate([_q[:, 3], _q[:, 3]])          # TGB adds inverse edges before taking the quantiles
        _vt, _tt = np.quantile(_ts2, [0.70, 0.85])
        _tr, _va, _te = _q[_q[:, 3] <= _vt], _q[(_q[:, 3] > _vt) & (_q[:, 3] <= _tt)], _q[_q[:, 3] > _tt]
        if (len(_tr), len(_va), len(_te)) != (387757, 81033, 81586):
            raise RuntimeError(f"split sizes {(len(_tr), len(_va), len(_te))} differ from TGB 2.0 (387,757 / 81,033 / 81,586)")
        os.makedirs(_dst, exist_ok=True)
        for _n, _a in (("train", _tr), ("valid", _va), ("test", _te)):
            np.savetxt(os.path.join(_dst, f"{_n}.txt"), _a, fmt="%d", delimiter="\\t")
        with open(os.path.join(_dst, "entity2id.txt"), "w") as _f:
            _f.writelines(f"{k}\\t{v}\\n" for k, v in _E.items())
        with open(os.path.join(_dst, "relation2id.txt"), "w") as _f:
            _f.writelines(f"{k}\\t{v}\\n" for k, v in _R.items())
        ev.log(f"    tkgl-smallpedia from the {_src}: {len(_E)} entities, {len(_R)} relations, split "
               f"{len(_tr)} / {len(_va)} / {len(_te)} (= TGB 2.0)")
    return (RAW,)
'''
a = s.index("    # ---- DATA AND CODE: RE-GCN splits"); b = s.index("    return (RAW,)\n", a) + len("    return (RAW,)\n")
s = s[:a] + DATA + s[b:]
rep("@app.cell\ndef _(WORK, ev, os):\n    # ---- DATA AND CODE: RE-GCN archive", "@app.cell\ndef _(WORK, ev, np, os):\n    # ---- DATA AND CODE: RE-GCN archive")
i = s.index("    # Closure learner: final-configuration ablation"); j = s.index('    """)', i)
s = s[:i] + f"""    # Closure learner on TGB 2.0 tkgl-smallpedia, seed {S}

    **Why.** The question is whether the pipeline and the witness regularities scale to the modern TGB 2.0 benchmarks.
    tkgl-smallpedia (Wikidata, 47,433 entities, 283 relations, 125 yearly steps, 550,376 facts) is evaluated by TGB
    1-vs-all with time-aware filtering, both directions, ties averaged: exactly our protocol, so the result compares
    directly with the TGB 2.0 leaderboard (CEN 61.2, RecurrencyBaseline 60.5, TLogic 59.5, RE-GCN 59.4) and with
    EdgeReMIND (61.36).

    **What runs.** The identical final configuration (cells, ComplEx and graph forecaster, 4-block cross-fitting,
    100,000 training questions, 400 trees) and every ablation arm, on smallpedia with TGB's own chronological split
    (checked against TGB's published split sizes). Entities have no name structure here, so the name cells are inert
    (as on YAGO and WIKI). Per-question reciprocal ranks are saved, so witness shares and the age law can be computed
    on smallpedia afterwards.

    **Time.** About 3 to 5 h on a molab GPU machine (smallpedia has 4x the entities and about 0.8x the facts of WIKI,
    which takes about 1 h in this configuration). Every phase is checkpointed to the bucket.

    **Results.** `hf://buckets/<bucket>/{P}/`: `results/abl_SMALLPEDIA_seed{S}.json`, `arrays/`,
    `reports/REPORT_seed{S}.md`, `logs/`.
""" + s[j:]
s = re.sub(r"^# Closure learner, final-configuration ablation \(one seed, six datasets\)\.", "# Closure learner on TGB 2.0 tkgl-smallpedia, one seed.", s, count=1, flags=re.M)
out = f"{ROOT}/not_in_paper/notebooks/{P}_seed{S}_molab.py"
open(out, "w").write(s)
print("built", out)
