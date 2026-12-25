"""Child process of the two Kaggle notebooks. `setup` tests the bucket and writes the data; `preflight logcl|dyhist` checks a model on the GPU
and measures it; `run <unit>` trains one unit on its GPU with exact resume (exit code 3: another session is training it); `report`."""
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
LOGCL, DYHIST = (os.path.join(WORK, x) for x in ("LogCL", "DyHist"))
SHIMS_FILE = os.path.join(WORK, "shims.txt")
DATA = {"norev18": ev.NOREV, "norev18ctrl": ev.NOREV_CTRL, "one": ev.ONE_COPY}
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


def setup():
    ok, msg = store().probe(HOST)
    ev.log(f"bucket: {'OK' if ok else 'FAILED'} - {msg}")
    if not ok:
        raise SystemExit("The Hugging Face bucket is not writable, so results would be lost. " + msg)
    ev.fetch_logcl(WORK, ev.log, ("ICEWS14", "ICEWS18"))
    ev.make_one_copy(LOGCL, ev.log)
    ev.make_one_copy_18(LOGCL, ev.log)
    ev.make_norev_18(LOGCL, ev.log)
    ev.fetch_dyhist(WORK, LOGCL, ev.log, ("ICEWS14", ev.ONE_COPY))
    shims = ev.write_list_shims(ev.write_logcl_shims(ev.write_tirgn_shims(WORK, ev.FD_SHIMS)))
    ev.atomic_write_bytes(SHIMS_FILE, shims.encode())


def logcl_fit(shims):
    """The largest day fixes the memory need; six evenly spaced days give the time per epoch."""
    for arm in ("released", "strict"):
        R = ev.LogCLRun(LOGCL, shims, ev.NOREV, 0, DEVICE, arm, ev.log); R.model.train()
        n = np.array([len(x) for x in R.train])
        if DEVICE == "cuda":
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        R.train_step(int(n.argmax()) or 1); t0 = time.time(); days = np.linspace(1, len(n) - 1, 2 if SMOKE else 6)
        for k in days:
            R.train_step(int(k))
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        sec = (time.time() - t0) / len(days)
        gb = f"{torch.cuda.max_memory_allocated() / 1e9:.1f} of {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB GPU memory, " if DEVICE == "cuda" else ""
        ev.log(f"    measured, LogCL {arm}: {gb}{sec:.2f} s per training day, so about {sec * (len(n) - 1) / 60:.1f} min of training per epoch")
        del R; gc.collect()


def run(unit):
    st = store(); name, seed = unit.rsplit("_seed", 1); kind, data, arm = name.split("_"); seed = int(seed)
    if st.read_json(f"results/{unit}.json", fresh=True):
        ev.log(f"{unit}: already done, skipped"); return 0
    claims = ev.Claims(st, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = that session has stopped
    if not claims.try_claim(unit, 1):
        ev.log(f"{unit}: another session is training it, or stopped less than 15 min ago"); return 3
    try:
        t0 = time.time(); shims = open(SHIMS_FILE).read(); ds = DATA[data]; ev.log(f"{unit}: start on {HOST}")
        commit = ev.LOGCL_COMMIT if kind == "logcl" else ev.DYHIST_COMMIT
        ck = ev.PhaseCkpt(st, unit, dict(commit=commit, seed=seed, arm=name, epochs=MAX_EPOCHS), every_min=EVERY_MIN, log=ev.log)
        go, repo = (ev.run_logcl, LOGCL) if kind == "logcl" else (ev.run_dyhist, DYHIST)
        res, dumps = go(repo, shims, ds, seed, arm, ev.log, ck, DEVICE, max_epochs=MAX_EPOCHS)
        rel, buf = f"arrays/{unit}.npz", io.BytesIO()
        np.savez_compressed(buf, **{f"{k}_{a}": v for k, d in dumps.items() for a, v in d.items()})
        ev.atomic_write_bytes(st._lpath(rel), buf.getvalue())
        if not st.put(rel):
            raise RuntimeError(f"upload of {rel} failed")
        if not st.write_json(f"results/{unit}.json", dict(res, unit=unit, host=HOST, commit=commit, session_h=(time.time() - t0) / 3600)):
            raise RuntimeError("upload of the result failed")
        ev.log(f"{unit}: finished and saved"); return 0
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc(); ev.log(f"{unit}: FAILED: {type(e).__name__}: {e}\n{tb}")
        st.write_json(f"results/{unit}.error.json", dict(error=f"{type(e).__name__}: {e}", traceback=tb, host=HOST)); return 1
    finally:
        claims.release(unit); st.put(f"logs/{HOST}.log")


def report(units):
    st = store(); R = {u: st.read_json(f"results/{u}.json", fresh=True) for u in units}
    out = ["| run | MRR, both directions | Hits@1/3/10 | best epoch | epochs run |", "|---|---|---|---|---|"]
    for u, r in R.items():
        t = r and r["test"]
        out.append(f"| {u} | {100 * t['half_mrr']:.2f} | {100 * t['h1']:.1f} / {100 * t['h3']:.1f} / {100 * t['h10']:.1f} | {r['best_epoch']} | {r['epochs']} |" if r else f"| {u} | not finished yet | | | |")
    for u in units:
        v = u.replace("_released_", "_strict_")
        if u != v and R[u] and R.get(v):
            out.append(f"\n{u.split('_released_')[0]}: the question list is worth {100 * (R[u]['test']['half_mrr'] - R[v]['test']['half_mrr']):+.2f} MRR.")
    ev.atomic_write_bytes(os.path.join(WORK, "report.md"), "\n".join(out).encode())


if MODE == "setup":
    setup()
elif MODE == "preflight":
    if DEVICE == "cuda":
        (torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")).sum().item()   # fails here if torch does not support the GPU
    store(); shims = open(SHIMS_FILE).read()
    if sys.argv[2] == "dyhist":
        ev.dyhist_preflight(DYHIST, shims, ev.ONE_COPY, ev.log, DEVICE)
    else:
        for d in (ev.NOREV,) if SMOKE else (ev.NOREV, ev.NOREV_CTRL):
            ev.logcl_preflight(LOGCL, shims, d, ev.log, DEVICE, False)
        logcl_fit(shims)
elif MODE == "run":
    sys.exit(run(sys.argv[2]))
elif MODE == "report":
    report(sys.argv[2:])
