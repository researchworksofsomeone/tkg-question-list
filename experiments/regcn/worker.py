"""Child process of the RE-GCN Kaggle notebook. `setup` tests the bucket and fetches code and data; `preflight ICEWS14|ICEWS18` checks the model on the GPU
and measures it; `run <unit>` trains one unit on its GPU with exact resume (exit code 3: another session is training it); `report`."""
import io, os, socket, sys, time, traceback
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
import ev

SMOKE = os.environ.get("EV_SMOKE") == "1"   # offline test hook only; never set on Kaggle
MODE, WORK, PREFIX = sys.argv[1], os.environ["EV_WORK"], os.environ["EV_PREFIX"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_EPOCHS = int(os.environ.get("EV_SMOKE_EPOCHS", "2")) if SMOKE else None
EVERY_MIN = float(os.environ.get("EV_CKPT_MIN", "10")) if SMOKE else 10
HOST = f"{socket.gethostname()}-{os.getpid()}"
REPO, SHIMS, folder = os.path.join(WORK, "RE-GCN"), os.path.join(WORK, "shims_rg"), lambda ds: os.path.join(WORK, "TransFIR", "data", ds)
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
    ev.fetch_pinned(WORK, "RE-GCN", ev.REGCN_URL, ev.REGCN_COMMIT, "src/rrgcn.py", ev.log)
    ev.fetch_pinned(WORK, "TransFIR", ev.TF_URL, ev.TF_COMMIT, "data/ICEWS18/train.txt", ev.log)
    for f in ("dgl/__init__.py", "dgl/function.py"):
        ev.atomic_write_bytes(os.path.join(SHIMS, f), ev.FD_SHIMS[f].encode())


def run(unit):
    st = store(); _, ds, s = unit.split("_"); seed = int(s[4:])
    if st.read_json(f"results/{unit}.json", fresh=True):
        ev.log(f"{unit}: already done, skipped"); return 0
    claims = ev.Claims(st, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = that session has stopped
    if not claims.try_claim(unit, 1):
        ev.log(f"{unit}: another session is training it, or stopped less than 15 min ago"); return 3
    try:
        t0 = time.time(); ev.log(f"{unit}: start on {HOST}")
        ck = ev.PhaseCkpt(st, unit, dict(commit=ev.REGCN_COMMIT, seed=seed, data=ds, epochs=MAX_EPOCHS), every_min=EVERY_MIN, log=ev.log)
        res, dumps = ev.run_regcn(REPO, SHIMS, folder(ds), seed, ev.log, ck, DEVICE, max_epochs=MAX_EPOCHS)
        rel, buf = f"arrays/{unit}.npz", io.BytesIO()
        np.savez_compressed(buf, **{f"{k}_{a}": v for k, d in dumps.items() for a, v in d.items()})
        ev.atomic_write_bytes(st._lpath(rel), buf.getvalue())
        if not st.put(rel):
            raise RuntimeError(f"upload of {rel} failed")
        if not st.write_json(f"results/{unit}.json", dict(res, unit=unit, host=HOST, commit=ev.REGCN_COMMIT, session_h=(time.time() - t0) / 3600)):
            raise RuntimeError("upload of the result failed")
        ev.log(f"{unit}: finished and saved"); return 0
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc(); ev.log(f"{unit}: FAILED: {type(e).__name__}: {e}\n{tb}")
        st.write_json(f"results/{unit}.error.json", dict(error=f"{type(e).__name__}: {e}", traceback=tb, host=HOST)); return 1
    finally:
        claims.release(unit); st.put(f"logs/{HOST}.log")


def report(units):
    st = store(); R = {u: st.read_json(f"results/{u}.json", fresh=True) for u in units}
    out = ["| run | MRR, new entities | the same at RE-GCN's own epoch choice | MRR, all questions | best epoch | epochs run |", "|---|---|---|---|---|---|"]
    for u in sorted(units):
        r = R[u]; out.append(f"| {u} | {100 * r['test']['new']['half_mrr']:.2f} | {100 * r['test_own_choice']['new']['half_mrr']:.2f} | {100 * r['test']['half_mrr']:.2f} | {r['best_epoch']} | {r['epochs']} |" if r else f"| {u} | not finished yet | | | | |")
    for ds, a, b, c in (("ICEWS14", 11.75, "17.41", "8.65"), ("ICEWS18", 9.47, "12.38 (seed 0)", "8.83 (seed 0)")):
        v = [100 * R[u]["test"]["new"]["half_mrr"] for u in units if R[u] and f"_{ds}_" in u]
        if v:
            out.append(f"\n{ds}, new entities: RE-GCN {np.mean(v):.2f} (mean of {len(v)}), published {a}. TransFIR with the day's list {b}, without it {c}.")
    ev.atomic_write_bytes(os.path.join(WORK, "report.md"), "\n".join(out).encode())


if MODE == "setup":
    setup()
elif MODE == "preflight":
    if DEVICE == "cuda":
        (torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")).sum().item()   # fails here if torch does not support the GPU
    store(); ev.regcn_preflight(REPO, SHIMS, folder(sys.argv[2]), ev.log, DEVICE)
elif MODE == "run":
    sys.exit(run(sys.argv[2]))
elif MODE == "report":
    report(sys.argv[2:])
