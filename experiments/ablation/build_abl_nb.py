"""Builds notebooks/closure_ablation_seed{0..3}_molab.py from the closure-ensemble notebook (same library, same
config) plus abl_ext.py. One notebook per seed; each runs all six datasets. Usage: python build_abl_nb.py"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.abspath(os.path.join(HERE, "../../notebooks"))
SRC = os.path.join(NB, "closure_ensemble_molab.py")
LAB = HERE

src = open(SRC).read()
lines = src.split("\n")


def find(pred, start=0):
    for i in range(start, len(lines)):
        if pred(lines[i]):
            return i
    raise KeyError


# ---- pieces of the source notebook ------------------------------------------------------------------------------
i_intro = find(lambda l: l.startswith("@app.cell(hide_code=True)"))
i_setup = find(lambda l: l.startswith("@app.cell"), i_intro + 1)
i_lib = find(lambda l: l.startswith("@app.cell"), i_setup + 1)
i_libend = find(lambda l: l.strip() == "import types as _types", i_lib) - 1
assert lines[i_libend].strip() == "'''"
i_cfg = find(lambda l: "# ---- CONFIG" in l, i_lib) - 2
i_bucket = find(lambda l: "# ---- BUCKET" in l, i_cfg) - 2
i_data = find(lambda l: "# ---- DATA AND CODE" in l, i_bucket) - 2
i_run = find(lambda l: "# ---- RUN" in l, i_data) - 2
header = "\n".join(lines[:i_intro])
setup = "\n".join(lines[i_setup:i_lib])
lib_head = "\n".join(lines[i_lib:i_libend])
lib_tail = "\n".join(lines[i_libend:i_cfg])
bucket = "\n".join(lines[i_bucket:i_data])
data = "\n".join(lines[i_data:i_run])

# ---- library patches: (1) features() records which candidates only the name-group cell proposed; (2) the
# ablation extension. Nothing else in the library changes.
a = "        parts = [np.argpartition(-f[:, j], k)[:k] for j in gen] + [np.nonzero(f[:, 2])[0]]"
b = "        sel = np.unique(np.concatenate(parts))"
assert lib_head.count(a) == 1 and lib_head.count(b) == 1
lib_head = lib_head.replace(a, a + "\n        n_struct = len(parts)   # parts proposed by structure alone (the name-group part comes after)")
lib_head = lib_head.replace(b, b + "\n        self.last_name_only = ~np.isin(sel, np.concatenate(parts[:n_struct]))")
lib_head = re.sub(r"^DUMP_CANDIDATES = True.*$", "DUMP_CANDIDATES = False   # not needed here (no candidate dumps in the ablation)", lib_head, flags=re.M)
ext = open(os.path.join(HERE, "abl_ext.py")).read()
assert "'''" not in ext
lib = lib_head + "\n" + ext + "\n" + lib_tail
data = data.replace("RE-GCN splits (our learner) and the authors' FreqDiff repository", "RE-GCN splits")
bucket = bucket.replace("# ---- BUCKET: credentials, probe", "# ---- BUCKET: credentials, probe")

header = re.sub(r"^# Closure learner: .*$", "# Closure learner, final-configuration ablation (one seed, six datasets). One notebook, no buttons, "
                "no time limit. Every result goes to the Hugging Face bucket.", header, flags=re.M)
assert "final-configuration ablation" in header

INTRO = r'''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Closure learner: final-configuration ablation, seed SEEDNUM, all six datasets

    **Why.** This notebook covers (1) the component ablation re-run on the *final* configuration (4-block temporal
    cross-fitting, 100,000 training questions, 400 trees), (2) an explicit ablation of cross-fitting, and (3) a model
    that reads no entity names at all. This notebook gives all three, for one seed. Four copies (seeds 0 to 3) run on
    four machines, independently.

    **What runs, per dataset.** Exactly the final closure learner (same code, same config as the closure-seeds,
    closure-ensemble and GDELT runs). On the same training questions it fits one ranker per arm:

    | arm | what changes |
    |---|---|
    | full | nothing (must reproduce the earlier runs, within GPU run-to-run noise of about 0.2) |
    | no_neural, no_graph_cell, no_complex_cell | the neural cells' columns are zeroed |
    | no_name_cells, no_two_hop, no_rule_cells, no_recency, no_popularity | that cell's columns are zeroed |
    | cells_only_recurrency | only repeat counts, ages, is_self and history length |
    | neural_only | only the neural cells |
    | structure_only | no names anywhere: name cells zeroed and name-proposed candidates removed (train and test) |
    | no_crossfit_stale | training rows get neural cells trained once before the training window (no refresh) |
    | no_crossfit_insample | training rows get cells trained on all facts before the first test day (in-sample) |
    | tiny_100x2, tiny_10x4 ... tiny_100x8, tiny_100x4_no_neural | capacity curve: 10 to 100 trees with 2, 4 or 8 leaves |
    | ga2m_400xd2 | 400 trees of depth 2: exactly a GA2M (main effects + pairwise interactions only), Lemma 1 |
    | gam_400x2 | 400 stumps: exactly an additive model (no interactions) |

    Each ranker is fitted on training questions only; valid and test are scored once. Per-question reciprocal ranks
    for every arm are saved for paired tests.

    **Time.** About 8.5 to 9 hours on a molab GPU machine for all six datasets: ICEWS14 ~0.5 h, YAGO ~0.5 h,
    WIKI ~1 h, ICEWS05-15 ~1.3 h, ICEWS18 ~1.5 h, GDELT ~3.8 h. This is the measured molab time of this exact
    configuration plus the 13 extra full-size rankers (timed on real ICEWS14 data) and the 8 small capacity and
    model-class rankers (each a fraction of a full fit). Every phase is checkpointed to the
    bucket, so a stop resumes where it was.

    **Results.** `hf://buckets/<bucket>/closure_ablation/`: `results/abl_<dataset>_seedSEEDNUM.json`,
    `arrays/`, `reports/REPORT_seedSEEDNUM.md`, `logs/`.
    """)
    return
'''

CFG = r'''@app.cell
def _(SMOKE, os):
    # ---- CONFIG (the final configuration, unchanged; fixed before any test result) ---------------------------------
    CFG = dict(
        datasets=["ICEWS14", "YAGO", "WIKI", "ICEWS05-15", "ICEWS18", "GDELT"], seeds=[SEEDNUM],
        prefix="closure_ablation",
        seed=0, lam=0.03, window=7, hist_cap=5000, hop_k=30, n_cand=300,
        ranker_train_quantile=0.4, crossfit_folds=4,
        conf_queries=60000, ranker_queries=100000, trees=400, ranker_seeds=1, multi_seed_arms=["full"],
        neural=True, neural_refit=True, dim=500, epochs=100,
        graph=True, graph_dim=200, graph_k=3, graph_epochs=30, graph_refit_epochs=10,
        ckpt_every_min=10,
    )
    if SMOKE:
        CFG.update(datasets=os.environ.get("EV_SMOKE_DATASETS", "ICEWS14").split(","), prefix="closure_ablation_smoke",
                   ranker_queries=int(os.environ.get("EV_SMOKE_Q", "3000")), conf_queries=5000,
                   trees=int(os.environ.get("EV_SMOKE_TREES", "50")), dim=int(os.environ.get("EV_SMOKE_DIM", "32")),
                   epochs=int(os.environ.get("EV_SMOKE_EP", "2")), graph_dim=32, graph_epochs=1, graph_refit_epochs=1,
                   ckpt_every_min=float(os.environ.get("EV_CKPT_MIN", "10")))
    return (CFG,)
'''

RUN = r'''@app.cell
def _(CFG, CLAIMS, DEVICE, HOST, RAW, STORE, ev, np, os):
    # ---- RUN: one unit per (dataset, seed); finished units are skipped -----------------------------------------------
    import traceback, gc, time, pickle

    def _save_pickle(rel, obj):
        _p = STORE._lpath(rel); os.makedirs(os.path.dirname(_p), exist_ok=True)
        with open(_p + ".tmp", "wb") as _f:
            pickle.dump(obj, _f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(_p + ".tmp", _p)
        if not STORE.put(rel):
            raise RuntimeError(f"upload of {rel} failed")

    def _unit(name, seed):
        _D = ev.load_dataset(RAW, name)
        _cfg = dict(CFG)
        for _k in ("datasets", "prefix", "seeds"):
            _cfg.pop(_k)
        _every = _cfg.pop("ckpt_every_min"); _cfg["seed"] = seed
        _ck = ev.PhaseCkpt(STORE, f"{name}_seed{seed}", _cfg, every_min=_every, log=ev.log)
        _sum, _arr = ev.run_dataset_abl(_D, _cfg, ev.log, device=DEVICE, ck=_ck)
        _save_pickle(f"arrays/abl_{name}_seed{seed}.pkl", _arr)
        _sum.update(host=HOST, dataset=name, seed=seed)
        if not STORE.write_json(f"results/abl_{name}_seed{seed}.json", _sum):
            raise RuntimeError("upload of the result failed")
        _t = _sum["results"]["test"]
        ev.log(f"{name}_seed{seed}: test MRR " + ", ".join(f"{a} {100 * _t[a]['MRR']:.2f}" for a in _sum["arms"]))
        del _D, _arr

    DONE = {}
    for _name in CFG["datasets"]:
        for _seed in CFG["seeds"]:
            _u = f"{_name}_seed{_seed}"
            if STORE.read_json(f"results/abl_{_u}.json"):
                ev.log(f"{_u}: already done, skipped"); DONE[_u] = True; continue
            while not CLAIMS.try_claim(_u, 1):
                _c = CLAIMS.holder(_u) or {}
                if str(_c.get("host", "")).rsplit("-", 1)[0] == HOST.rsplit("-", 1)[0]:
                    ev.log(f"{_u}: the claim is from an earlier kernel on this machine (it stopped); taking over")
                    CLAIMS.release(_u)
                    continue
                ev.log(f"{_u}: claimed by {_c.get('host', '?')} on another machine. This seed has its own notebook, so "
                       f"that is probably a second copy of it; waiting (a stopped machine's claim lapses after "
                       f"{CLAIMS.stale / 60:.0f} min), checking again in 5 min")
                time.sleep(300)
            try:
                ev.log(f"{_u}: start on {HOST}")
                _unit(_name, _seed)
                DONE[_u] = True
            except Exception as _e:  # noqa: BLE001
                _tb = traceback.format_exc()
                STORE.write_json(f"results/abl_{_u}.error.json", dict(error=f"{type(_e).__name__}: {_e}", traceback=_tb, host=HOST))
                ev.log(f"{_u}: FAILED: {type(_e).__name__}: {_e}\n{_tb}")
                CLAIMS.release(_u); STORE.put(f"logs/{HOST}.log")
                raise RuntimeError(f"{_u} failed: {type(_e).__name__}: {_e}. The notebook stopped here; nothing else ran.") from None
            finally:
                CLAIMS.release(_u)
                STORE.put(f"logs/{HOST}.log")
                gc.collect()
    return (DONE,)
'''

REPORT = r'''@app.cell
def _(CFG, DONE, STORE, ev, mo):
    # ---- REPORT (this seed; the paper table pools the four seed notebooks) ------------------------------------------
    # earlier test MRR of the identical "full" configuration (x100; GPU run-to-run spread is about 0.2)
    EARLIER = {"ICEWS14": {1: (47.54, 47.69), 2: (47.59, 47.65), 3: (47.62, 47.78)},
               "ICEWS18": {1: (35.16, 35.27), 2: (35.20, 35.27), 3: (35.23, 35.24)},
               "ICEWS05-15": {1: (53.27, 53.31), 2: (53.14, 53.20), 3: (53.32, 53.33)},
               "YAGO": {0: (92.06, 92.08), 1: (92.01, 92.07), 2: (92.07, 92.11), 3: (92.07, 92.14)},
               "WIKI": {0: (83.41, 83.49), 1: (83.35, 83.57), 2: (83.46, 83.62), 3: (83.51, 83.59)},
               "GDELT": {0: (26.32, 26.32), 1: (26.32, 26.32), 2: (26.25, 26.25), 3: (26.37, 26.37)}}
    _seed = CFG["seeds"][0]
    _arms = list(ev.ARMS)
    _rows = ["| dataset | " + " | ".join(_arms) + " | recall | recall (structure only) | full vs earlier runs |",
             "|---|" + "---|" * (len(_arms) + 3)]
    for _n in CFG["datasets"]:
        _r = STORE.read_json(f"results/abl_{_n}_seed{_seed}.json")
        if not _r:
            _rows.append(f"| {_n} | not run yet |"); continue
        _t = _r["results"]["test"]
        _f = 100 * _t["full"]["MRR"]
        _cells = [f"{_f:.2f}" if _a == "full" else (f"{100 * _t[_a]['MRR']:.2f} ({100 * _t[_a]['MRR'] - _f:+.2f})"
                                                    if _a in _t else "-") for _a in _arms]
        _e = EARLIER.get(_n, {}).get(_seed)
        _chk = "no earlier run" if _e is None else (
            f"earlier {_e[0]:.2f}-{_e[1]:.2f}: " + ("OK" if _e[0] - 0.3 <= _f <= _e[1] + 0.3 else "DIFFERS, check"))
        _rows.append(f"| {_n} | " + " | ".join(_cells) + f" | {100 * _t['candidate_recall']:.1f} | "
                     f"{100 * _t['candidate_recall_structure_only']:.1f} | {_chk} |")
    REPORT = (f"# Final-configuration ablation, seed {_seed} (test, time-aware filtered MRR x100; change vs full)\n\n"
              + "\n".join(_rows) + "\n")
    _p2 = STORE._lpath(f"reports/REPORT_seed{_seed}.md")
    ev.atomic_write_bytes(_p2, REPORT.encode())
    STORE.put(f"reports/REPORT_seed{_seed}.md")
    mo.md(REPORT)
    return
'''

FOOT = '''

if __name__ == "__main__":
    app.run()
'''


def build(seed, token_free=False):
    parts = [header, INTRO.replace("SEEDNUM", str(seed)), setup, lib, CFG.replace("SEEDNUM", str(seed)),
             bucket, data, RUN, REPORT]
    out = "\n\n".join(p.rstrip("\n") for p in parts) + FOOT
    if token_free:
        out = re.sub(r'hf_[A-Za-z0-9]{20,}', '<HF_TOKEN_REMOVED>', out)
    return out


if __name__ == "__main__":
    for s in range(4):
        with open(os.path.join(NB, f"closure_ablation_seed{s}_molab.py"), "w") as f:
            f.write(build(s))
    print("built 4 notebooks")
