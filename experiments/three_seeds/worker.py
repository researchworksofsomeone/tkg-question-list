"""Child process of the six seed notebooks. `setup <units>` tests the bucket and writes code and data; `preflight <model:data>` checks a model on the
GPU and measures it; `run <unit>` trains one unit on its GPU with exact resume (exit code 3: another session is training it); `report <units>`.
A unit is <model>_<data>_<arm>_seed<k>. Data: orig = ICEWS14, i18 = ICEWS18, gdelt = GDELT, one / one18 = ICEWS14 / ICEWS18 with one row per event,
own18 = ICEWS18 in the setting of TransFIR's authors."""
import gc, io, json, os, socket, sys, time, traceback
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import ev

SMOKE = os.environ.get("EV_SMOKE") == "1"   # offline test hook only; never set on Kaggle
MODE, WORK, PREFIX = sys.argv[1], os.environ["EV_WORK"], os.environ["EV_PREFIX"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_EPOCHS = int(os.environ.get("EV_SMOKE_EPOCHS", "2")) if SMOKE else None   # None = the authors' setting
EVERY_MIN = float(os.environ.get("EV_CKPT_MIN", "10")) if SMOKE else 10
HOST = f"{socket.gethostname()}-{os.getpid()}"
LOGCL, DYHIST, TRANSFIR, RETEMP = (os.path.join(WORK, x) for x in ("LogCL", "DyHist", "TransFIR", "retemp"))
SHIMS_FILE = os.path.join(WORK, "shims.txt")
DATA = {"orig": "ICEWS14", "one": ev.ONE_COPY, "i18": "ICEWS18", "own18": "ICEWS18", "one18": ev.ONE_COPY_18, "gdelt": "GDELT"}
COMMIT = {"logcl": ev.LOGCL_COMMIT, "dyhist": ev.DYHIST_COMMIT, "transfir": ev.TRANSFIR_COMMIT, "retemp": ev.LIST_REPOS["retemp"][1]}
base = lambda data: "ICEWS14" if data in ("orig", "one") else "ICEWS18"
names_file = lambda data: os.path.join(WORK, f"bert_{base(data)}.npy")
folder = lambda data: os.path.join(RETEMP if data == "gdelt" else LOGCL, "data", DATA[data])
parts = lambda unit: (*unit.rsplit("_seed", 1)[0].split("_"), int(unit.rsplit("_seed", 1)[1]))   # model, data, arm, seed
if DEVICE != "cuda" and MODE in ("preflight", "run"):
    if not SMOKE:
        raise SystemExit("No GPU found. In Kaggle: Settings, Accelerator, GPU T4 x2.")
    torch.Tensor.cuda = lambda self, *a, **k: self   # offline CPU test hook only


def store():
    local = os.environ.get("EV_LOCAL_BUCKET")   # offline test hook only
    b, t, _ = ev.find_credentials(WORK, os.getcwd())
    s = ev.Store(WORK, b, t, prefix=PREFIX, local_dir=os.path.abspath(local) if local else None)
    ev.set_logfile(os.path.join(WORK, "logs", f"{HOST}.log"))
    return s


def transfir_settings(data):
    """The settings of the authors' README: chains of 30 events and 3 layers on ICEWS14, 15 events and 2 layers on ICEWS18."""
    ev.TF_CFG.update(dict(chain=30, layers=3) if base(data) == "ICEWS14" else dict(chain=15, layers=2))


def setup(units):
    ok, msg = store().probe(HOST)
    ev.log(f"bucket: {'OK' if ok else 'FAILED'} - {msg}")
    if not ok:
        raise SystemExit("The Hugging Face bucket is not writable, so results would be lost. " + msg)
    kinds, data = {parts(u)[0] for u in units}, {parts(u)[1] for u in units}
    ev.fetch_logcl(WORK, ev.log, tuple(sorted({base(d) for d in data if d != "gdelt"} | {"ICEWS14"})))
    if "one" in data:
        ev.make_one_copy(LOGCL, ev.log)
    if "one18" in data:
        ev.make_one_copy_18(LOGCL, ev.log)
    if "dyhist" in kinds:
        ev.fetch_dyhist(WORK, LOGCL, ev.log, tuple(sorted({DATA[parts(u)[1]] for u in units if u.startswith("dyhist")})))
    if "retemp" in kinds:
        ev.fetch_list_models(WORK, ev.log, ("retemp",))
    if "transfir" in kinds:
        ev.fetch_transfir(WORK, ev.log)
        for b in sorted({base(parts(u)[1]) for u in units if u.startswith("transfir")}):
            d, x = (os.path.join(r, "data", b) for r in (LOGCL, TRANSFIR)); names = ev.entity_names(os.path.join(d, "entity2id.txt")); out = os.path.join(WORK, f"bert_{b}.npy")
            for f in ("train.txt", "valid.txt", "test.txt"):   # their files and ours must hold the same rows in the same order
                if not np.array_equal(*(np.loadtxt(os.path.join(y, f), dtype=np.int64)[:, :4] for y in (d, x))):
                    raise RuntimeError(f"{b} {f} differs between TransFIR and LogCL")
            if names != ev.entity_names(os.path.join(x, "entity2id.txt")):
                raise RuntimeError(f"{b} entity names differ between TransFIR and LogCL")
            if not os.path.exists(out):
                np.save(out + ".tmp.npy", ev.bert_vectors(names, DEVICE, ev.log)); os.replace(out + ".tmp.npy", out)
    shims = ev.write_list_shims(ev.write_logcl_shims(ev.write_tirgn_shims(WORK, ev.FD_SHIMS)))
    ev.atomic_write_bytes(SHIMS_FILE, shims.encode())


def fit(name, runs, sizes, days):
    """One step on the largest day fixes the memory need; evenly spaced days give the training time per epoch."""
    n = np.array(sizes)
    for arm, step in runs:
        if DEVICE == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        step(int(days[int(n[days].argmax())])); t0 = time.time(); pick = np.linspace(0, len(days) - 1, 2 if SMOKE else 12)
        for k in pick:
            step(int(days[int(k)]))
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        sec = (time.time() - t0) / len(pick)
        gb = f"{torch.cuda.max_memory_allocated() / 1e9:.1f} of {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB GPU memory, " if DEVICE == "cuda" else ""
        ev.log(f"    measured, {name} {arm}: {gb}{sec:.2f} s per training day, so about {sec * len(days) / 60:.1f} min of training per epoch")


def preflight(key):
    if DEVICE == "cuda":
        (torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")).sum().item()   # fails here if torch does not support the GPU
    store(); shims = open(SHIMS_FILE).read(); kind, data = key.split(":")
    if kind == "dyhist":
        ev.dyhist_preflight(DYHIST, shims, DATA[data], ev.log, DEVICE)
    elif kind == "logcl":
        ev.logcl_preflight(LOGCL, shims, DATA[data], ev.log, DEVICE, False)
        for arm in ("released", "strict"):
            R = ev.LogCLRun(LOGCL, shims, DATA[data], 0, DEVICE, arm, ev.log); R.model.train()
            fit(f"LogCL {data}", [(arm, R.train_step)], [len(x) for x in R.train], np.arange(1, len(R.train))); del R; gc.collect()
    elif kind == "retemp":
        ev.list_preflight("retemp", RETEMP, shims, folder(data), DEVICE, ev.log)
        for arm in ("released", "strict"):
            R = ev.LIST_MODELS["retemp"](RETEMP, shims, folder(data), 0, DEVICE, arm); R.model.train()
            fit(f"Re-Temp {data}", [(arm, R.train_step)], [len(x) for x in R.days], np.array(R.train_days())); del R; gc.collect()
    else:
        transfir_settings(data)
        ev.transfir_preflight(TRANSFIR, folder(data), names_file(data), data == "own18", ev.log, DEVICE, ("released", "yesterday" if data == "own18" else "strict"))


def train(kind, data, arm, seed, ck):
    kw = dict(max_epochs=MAX_EPOCHS)
    if kind == "transfir":
        transfir_settings(data)
        return ev.run_transfir(TRANSFIR, folder(data), names_file(data), seed, arm, data == "own18", ev.log, ck, DEVICE, **kw)
    shims = open(SHIMS_FILE).read()
    if kind == "retemp":
        return ev.run_list_model("retemp", RETEMP, shims, folder(data), data, seed, arm, ev.log, ck, DEVICE, **kw)
    go, repo = (ev.run_logcl, LOGCL) if kind == "logcl" else (ev.run_dyhist, DYHIST)
    return go(repo, shims, DATA[data], seed, arm, ev.log, ck, DEVICE, **kw)


def run(unit):
    st = store(); kind, data, arm, seed = parts(unit)
    if st.read_json(f"results/{unit}.json", fresh=True):
        ev.log(f"{unit}: already done, skipped"); return 0
    claims = ev.Claims(st, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = that session has stopped
    if not claims.try_claim(unit, 1):
        ev.log(f"{unit}: another session is training it, or stopped less than 15 min ago"); return 3
    try:
        t0 = time.time(); ev.log(f"{unit}: start on {HOST}")
        ck = ev.PhaseCkpt(st, unit, dict(commit=COMMIT[kind], seed=seed, arm=f"{kind}_{data}_{arm}", epochs=MAX_EPOCHS), every_min=EVERY_MIN, log=ev.log)
        res, dumps = train(kind, data, arm, seed, ck)
        rel, buf = f"arrays/{unit}.npz", io.BytesIO()
        np.savez_compressed(buf, **{f"{k}_{a}": v for k, d in dumps.items() for a, v in d.items()})
        ev.atomic_write_bytes(st._lpath(rel), buf.getvalue())
        if not st.put(rel):
            raise RuntimeError(f"upload of {rel} failed")
        if not st.write_json(f"results/{unit}.json", dict(res, unit=unit, host=HOST, commit=COMMIT[kind], session_h=(time.time() - t0) / 3600)):
            raise RuntimeError("upload of the result failed")
        ev.log(f"{unit}: finished and saved"); return 0
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc(); ev.log(f"{unit}: FAILED: {type(e).__name__}: {e}\n{tb}")
        st.write_json(f"results/{unit}.error.json", dict(error=f"{type(e).__name__}: {e}", traceback=tb, host=HOST)); return 1
    finally:
        claims.release(unit); st.put(f"logs/{HOST}.log")


def report(units):
    st = store(); R = {u: st.read_json(f"results/{u}.json", fresh=True) for u in units}; M = {}
    out = ["| run | test MRR | Hits@1/3/10 | best epoch | epochs run |", "|---|---|---|---|---|"]
    for u, r in R.items():
        if r:
            t = r["test"]["new"] if parts(u)[1] == "own18" else r["test"]; M[u] = 100 * t["half_mrr"]
            out.append(f"| {u} | {M[u]:.2f} | {100 * t['h1']:.1f} / {100 * t['h3']:.1f} / {100 * t['h10']:.1f} | {r['best_epoch']} | {r['epochs']} |")
        else:
            out.append(f"| {u} | not finished yet | | | |")
    for u in units:
        v = u.replace("_released_", "_strict_")
        if u != v and u in M and v in M:
            out.append(f"\n{u.replace('_released', '')}: the question list is worth {M[u] - M[v]:+.2f} MRR.")
    n = len(units) - len(M); out.append("\n**All runs of this notebook are finished.**" if not n else f"\n**{n} of {len(units)} runs are still open. Run this notebook again.**")
    ev.atomic_write_bytes(os.path.join(WORK, "report.md"), "\n".join(out).encode())


if MODE == "setup":
    setup(sys.argv[2:])
elif MODE == "open":   # which model and data pairs still have unfinished runs
    st = store(); print("OPEN " + " ".join(sorted({":".join(parts(u)[:2]) for u in sys.argv[2:] if not st.read_json(f"results/{u}.json", fresh=True)})))
elif MODE == "preflight":
    preflight(sys.argv[2])
elif MODE == "run":
    sys.exit(run(sys.argv[2]))
elif MODE == "report":
    report(sys.argv[2:])
