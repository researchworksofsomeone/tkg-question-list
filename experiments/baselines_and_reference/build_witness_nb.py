"""Assembles witness_law_molab.py: witness levels of every test question on six benchmarks, and the per-level MRR of
our learner, FreqDiff, the arbiter and the oracle from the finished closure_experts run. CPU only, no training."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
src = open(os.path.join(HERE, "build_experts_nb.py")).read()
src = src.replace('open(os.path.join(HERE, "lib_blend.py")).read()]', 'open(os.path.join(HERE, "lib_blend.py")).read(), open(os.path.join(HERE, "lib_witness.py")).read()]')
tmp = os.path.join(HERE, "_experts_tmp3.py")
sys.argv = ["x", tmp]
exec(compile(src, "b", "exec"), {"__file__": os.path.join(HERE, "build_experts_nb.py")})
nb = open(tmp).read(); os.remove(tmp)

def cut(text, start, end, new):
    i, j = text.index(start), text.index(end)
    return text[:i] + new + text[j:]

MD = '''@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Witness law: what the history witnesses bounds what any forecaster can score

    **Claim under test (research notebook #78).** A test question's *witness level*, read from the history before
    the query time, predicts the score of every model, whatever its architecture:
    W3 the same event was seen, W2 the pair was seen with another relation, W1 the answer is two hops away,
    W0 the answer is farther, Wn the answer entity was never seen.

    **What runs (CPU only, no training).** For each of six benchmarks, the witness level of every test question. For
    ICEWS14, ICEWS18 and ICEWS05-15 it also reads the per-question results of the finished `closure_experts` run (our
    learner, FreqDiff, the arbiter) and reports MRR per level, plus the oracle that takes the better model per
    question. Each dataset is saved as soon as it is done and skipped on a rerun. No retries: on any error the notebook
    stops at once with the full message.

    **Results.** `hf://buckets/<bucket>/witness_law/`: `results/*.json`, `reports/REPORT.md`, `logs/`.
    """)
    return


@app.cell
def _():
    # ---- SETUP'''
nb = cut(nb, "@app.cell(hide_code=True)\ndef _(mo):\n    mo.md(r\"\"\"\n    # Expert arbiter", "@app.cell\ndef _():\n    # ---- SETUP", "")
nb = nb.replace("@app.cell\ndef _():\n    # ---- SETUP", MD, 1)

CFG_CELL = '''@app.cell
def _(SMOKE, os):
    # ---- CONFIG ---------------------------------------------------------------------------------------------------
    CFG = dict(datasets=["ICEWS14", "ICEWS18", "ICEWS05-15", "GDELT", "YAGO", "WIKI"], prefix="witness_law",
               experts_prefix="closure_experts", with_models=["ICEWS14", "ICEWS18", "ICEWS05-15"])
    if SMOKE:
        CFG.update(datasets=["ICEWS14"], prefix="witness_law_smoke", experts_prefix="closure_experts_smoke")
    return (CFG,)


'''
nb = cut(nb, "@app.cell\ndef _(SMOKE, os):\n    # ---- CONFIG", "@app.cell\ndef _(CFG, ev, os):\n    # ---- BUCKET", CFG_CELL)
nb = nb.replace('''    _fd_local = os.environ.get("EV_FD_REPO")    # offline test hook only (a local clone)
    FD_REPO = os.path.abspath(_fd_local) if _fd_local else ev.fetch_freqdiff(WORK, ev.log)
    SHIMS = ev.write_shims(WORK)
    return FD_REPO, RAW, SHIMS''', '''    return (RAW,)''')
nb = nb.replace("    CLAIMS = ev.Claims(STORE, HOST)", "    CLAIMS = ev.Claims(STORE, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = stopped")

RUN = '''@app.cell
def _(CFG, HOST, RAW, STORE, WORK, ev, np, os):
    # ---- RUN: witness levels per dataset; per-level MRR of each model where the experts run saved per-question data --
    import traceback, gc, pickle
    _lb = os.environ.get("EV_LOCAL_BUCKET")
    IN = ev.Store(os.path.join(WORK, "in_experts"), STORE.bucket, STORE.token, prefix=CFG["experts_prefix"],
                  local_dir=os.path.abspath(_lb) if _lb else None)
    def _mrr_by_level(lev, rr):
        out = {}
        for _k, _n in ev.WITNESS_LEVELS:
            _m = lev == _k
            out[_n] = dict(n=int(_m.sum()), MRR=float(rr[_m].mean()) if _m.any() else None,
                           hits1=float((rr[_m] == 1).mean()) if _m.any() else None)
        return out
    for _name in CFG["datasets"]:
        if STORE.read_json(f"results/witness_{_name}.json"):
            ev.log(f"{_name}: already done, skipped"); continue
        try:
            ev.log(f"{_name}: witness levels on {HOST}")
            _D = ev.load_dataset(RAW, _name)
            _M = ev.EventCells(_D)
            _Q = _M.te[np.argsort(_M.te[:, 3], kind="stable")]
            _lev = ev.witness_levels(_M, _Q, ev.log)
            _res = dict(dataset=_name, n_test=int(len(_Q)), host=HOST,
                        share={_n: float(np.mean(_lev == _k)) for _k, _n in ev.WITNESS_LEVELS})
            if _name in CFG["with_models"]:
                if not IN.get(f"arrays/blend_{_name}.pkl"):
                    raise FileNotFoundError(f"{CFG['experts_prefix']}/arrays/blend_{_name}.pkl is not in the bucket")
                with open(IN._lpath(f"arrays/blend_{_name}.pkl"), "rb") as _f:
                    _arr = pickle.load(_f)
                _pos = {}
                for _i, _q in enumerate(map(tuple, _Q.tolist())):
                    _pos.setdefault(_q, []).append(_i)
                _ix = np.array([_pos[tuple(_k)].pop(0) for _k in _arr["keys"].tolist()])
                _l = _lev[_ix]
                _res["models"] = {}
                for _a in ("ours", "freqdiff", "blend"):
                    _res["models"][_a] = _mrr_by_level(_l, _arr[_a].astype(float))   # per-question reciprocal ranks
                _res["models"]["oracle"] = _mrr_by_level(_l, np.maximum(_arr["ours"], _arr["freqdiff"]).astype(float))
            if not STORE.write_json(f"results/witness_{_name}.json", _res):
                raise RuntimeError("upload of the result failed")
            ev.log(f"{_name}: " + "  ".join(f"{_n.split()[0]} {100 * _v:.1f}%" for _n, _v in _res["share"].items()))
            del _D, _M
        except Exception as _e:  # noqa: BLE001
            _tb = traceback.format_exc()
            STORE.write_json(f"results/{_name}.error.json", dict(error=f"{type(_e).__name__}: {_e}", traceback=_tb, host=HOST))
            ev.log(f"{_name}: FAILED: {type(_e).__name__}: {_e}\\\\n{_tb}")
            STORE.put(f"logs/{HOST}.log")
            raise RuntimeError(f"{_name} failed: {type(_e).__name__}: {_e}. The notebook stopped here; nothing else ran.") from None
        finally:
            STORE.put(f"logs/{HOST}.log")
            gc.collect()
    DONE = True
    return (DONE,)


@app.cell
def _(CFG, DONE, STORE, ev, mo):
    # ---- REPORT ---------------------------------------------------------------------------------------------------
    _short = [_n.split()[0] for _k, _n in ev.WITNESS_LEVELS]
    _rows = ["| dataset | " + " | ".join(_short) + " |", "|---|" + "---|" * len(_short)]
    _mrows = ["| dataset | model | " + " | ".join(_short) + " |", "|---|---|" + "---|" * len(_short)]
    for _n in CFG["datasets"]:
        _r = STORE.read_json(f"results/witness_{_n}.json")
        if not _r:
            _rows.append(f"| {_n} | not run yet |"); continue
        _rows.append(f"| {_n} | " + " | ".join(f"{100 * _v:.1f}%" for _v in _r["share"].values()) + " |")
        for _a, _lv in (_r.get("models") or {}).items():
            _mrows.append(f"| {_n} | {_a} | " + " | ".join("-" if _v["MRR"] is None else f"{100 * _v['MRR']:.1f}"
                                                         for _v in _lv.values()) + " |")
    REPORT = ("# Witness law\\n\\n## Share of test questions per witness level\\n\\n" + "\\n".join(_rows)
              + "\\n\\n## Test MRR x100 per witness level\\n\\n" + "\\n".join(_mrows) + "\\n")
    _p2 = STORE._lpath("reports/REPORT.md")
    ev.atomic_write_bytes(_p2, REPORT.encode())
    STORE.put("reports/REPORT.md")
    mo.md(REPORT)
    return


'''
nb = cut(nb, "@app.cell\ndef _(CFG, CLAIMS, DEVICE, FD, FD_REPO", 'if __name__ == "__main__":', RUN)
nb = nb.replace("DUMP_CANDIDATES = True   # the expert arbiter needs every valid/test question's candidates and scores",
                "DUMP_CANDIDATES = False   # not used here")
nb = nb.replace("# Expert arbiter for event forecasting: our closure learner and FreqDiff (the 2026 state of the art) as two experts,\n# arbitrated per question.",
                "# Witness law: witness levels of every test question and per-level MRR of each model. CPU only, no training.")
open(OUT, "w").write(nb)
print("written", OUT, len(nb.splitlines()), "lines")
