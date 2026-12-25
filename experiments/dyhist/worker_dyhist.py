"""Child process of the Kaggle notebook. `worker.py setup` tests the bucket and fetches code and data; `worker.py preflight` checks the
model on the GPU; `worker.py run <version>` trains one version on the GPU it is given, with exact resume from the bucket."""
import gc, io, os, socket, sys, time, traceback
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import ev

SMOKE = os.environ.get("EV_SMOKE") == "1"   # offline test hook only; never set on Kaggle
MODE, WORK, PREFIX = sys.argv[1], os.environ["EV_WORK"], os.environ["EV_PREFIX"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_EPOCHS = int(os.environ.get("EV_SMOKE_EPOCHS", "2")) if SMOKE else None   # None = the authors' setting
EVERY_MIN = float(os.environ.get("EV_CKPT_MIN", "10")) if SMOKE else 10
HOST = f"{socket.gethostname()}-{os.getpid()}"
if DEVICE != "cuda" and MODE != "setup":
    if not SMOKE:
        raise SystemExit("No GPU found. In Kaggle: Settings, Accelerator, GPU T4 x2.")
    torch.Tensor.cuda = lambda self, *a, **k: self   # offline CPU test hook only


def store():
    local = os.environ.get("EV_LOCAL_BUCKET")   # offline test hook only
    b, t, src = ev.find_credentials(WORK, os.getcwd())
    s = ev.Store(WORK, b, t, prefix=PREFIX, local_dir=os.path.abspath(local) if local else None)
    ev.set_logfile(os.path.join(WORK, "logs", f"{HOST}.log"))
    return s


def code():
    logcl = ev.fetch_logcl(WORK, ev.log, ("ICEWS14",))
    return ev.fetch_dyhist(WORK, logcl, ev.log), ev.write_list_shims(ev.write_logcl_shims(ev.write_tirgn_shims(WORK, ev.FD_SHIMS)))


def run(arm):
    unit = f"dyhist_orig_{arm}_seed0"; st = store()
    if st.read_json(f"results/{unit}.json"):
        ev.log(f"{unit}: already done, skipped"); return
    claims = ev.Claims(st, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = that session has stopped
    while not claims.try_claim(unit, 1):
        ev.log(f"{unit}: another session holds it. If that session has stopped, this one resumes the run within about 15 min.")
        time.sleep(300)
        if st.read_json(f"results/{unit}.json", fresh=True):
            ev.log(f"{unit}: finished by the other session"); return
    try:
        t0 = time.time(); repo, shims = code(); ev.log(f"{unit}: start on {HOST}")
        ck = ev.PhaseCkpt(st, unit, dict(commit=ev.DYHIST_COMMIT, seed=0, arm=f"dyhist_orig_{arm}", epochs=MAX_EPOCHS), every_min=EVERY_MIN, log=ev.log)
        res, dumps = ev.run_dyhist(repo, shims, "ICEWS14", 0, arm, ev.log, ck, DEVICE, max_epochs=MAX_EPOCHS)
        rel, buf = f"arrays/{unit}.npz", io.BytesIO()
        ev.np.savez_compressed(buf, **{f"{k}_{a}": v for k, d in dumps.items() for a, v in d.items()})
        ev.atomic_write_bytes(st._lpath(rel), buf.getvalue())
        if not st.put(rel):
            raise RuntimeError(f"upload of {rel} failed")
        if not st.write_json(f"results/{unit}.json", dict(res, host=HOST, commit=ev.DYHIST_COMMIT, session_h=(time.time() - t0) / 3600)):
            raise RuntimeError("upload of the result failed")
        ev.log(f"{unit}: finished and saved")
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc(); ev.log(f"{unit}: FAILED: {type(e).__name__}: {e}\n{tb}")
        st.write_json(f"results/{unit}.error.json", dict(error=f"{type(e).__name__}: {e}", traceback=tb, host=HOST))
        raise SystemExit(1)
    finally:
        claims.release(unit); st.put(f"logs/{HOST}.log"); gc.collect()


if MODE == "setup":
    ok, msg = store().probe(HOST)
    ev.log(f"bucket: {'OK' if ok else 'FAILED'} - {msg}")
    if not ok:
        raise SystemExit("The Hugging Face bucket is not writable, so results would be lost. " + msg)
    code()
elif MODE == "preflight":
    if DEVICE == "cuda":
        (torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")).sum().item()   # fails here if torch does not support the GPU
    store(); ev.dyhist_preflight(*code(), "ICEWS14", ev.log, DEVICE)
elif MODE == "run":
    run(sys.argv[2])
