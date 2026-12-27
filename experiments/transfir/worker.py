"""Child process of the TransFIR Kaggle notebook. `setup` tests the bucket and writes code, data and name vectors; `preflight own|std` checks the
model on the GPU and measures it; `run <unit>` trains one unit on its GPU with exact resume (exit code 3: another session is training it); `report`."""
import io, json, os, socket, sys, time, traceback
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
LOGCL, REPO, NAMES = (os.path.join(WORK, x) for x in ("LogCL", "TransFIR", "bert_ICEWS14.npy"))
DATA = {"own": ev.TF_DATA, "std": ev.TF_DATA, "one": ev.ONE_COPY}   # own: the authors' setting; std: ours; one: ours, one row per event
folder = lambda k: os.path.join(LOGCL, "data", DATA[k])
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
    ev.fetch_logcl(WORK, ev.log, ("ICEWS14",))
    ev.make_one_copy(LOGCL, ev.log)
    ev.fetch_transfir(WORK, ev.log)
    names = ev.entity_names(os.path.join(folder("std"), "entity2id.txt"))
    for f in ("train.txt", "valid.txt", "test.txt"):   # their files and ours must hold the same rows in the same order
        if not np.array_equal(*(np.loadtxt(os.path.join(d, f), dtype=np.int64)[:, :4] for d in (folder("std"), os.path.join(REPO, "data", "ICEWS14")))):
            raise RuntimeError(f"ICEWS14 {f} differs between TransFIR and LogCL")
    if names != ev.entity_names(os.path.join(REPO, "data", "ICEWS14", "entity2id.txt")):
        raise RuntimeError("ICEWS14 entity names differ between TransFIR and LogCL")
    if not os.path.exists(NAMES):
        np.save(NAMES + ".tmp.npy", ev.bert_vectors(names, DEVICE, ev.log)); os.replace(NAMES + ".tmp.npy", NAMES)


def run(unit):
    st = store(); name, seed = unit.rsplit("_seed", 1); _, data, arm = name.split("_"); seed = int(seed)
    if st.read_json(f"results/{unit}.json", fresh=True):
        ev.log(f"{unit}: already done, skipped"); return 0
    claims = ev.Claims(st, HOST, stale_min=15)   # heartbeat every 5 min; 15 min of silence = that session has stopped
    if not claims.try_claim(unit, 1):
        ev.log(f"{unit}: another session is training it, or stopped less than 15 min ago"); return 3
    try:
        t0 = time.time(); ev.log(f"{unit}: start on {HOST}")
        commit = ev.TRANSFIR_COMMIT
        ck = ev.PhaseCkpt(st, unit, dict(commit=commit, seed=seed, arm=name, epochs=MAX_EPOCHS), every_min=EVERY_MIN, log=ev.log)
        res, dumps = ev.run_transfir(REPO, folder(data), NAMES, seed, arm, data == "own", ev.log, ck, DEVICE, max_epochs=MAX_EPOCHS)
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
    st = store(); R = {u: st.read_json(f"results/{u}.json", fresh=True) for u in units}; M = {}
    out = ["| run | MRR, all questions | MRR, new entities | Hits@1/3/10 | best epoch | epochs run |", "|---|---|---|---|---|---|"]
    for u, r in R.items():
        t = r and r["test"]
        if r:
            M[u] = 100 * (t["new"] if "_own_" in u else t)["half_mrr"]
        out.append(f"| {u} | {100 * t['half_mrr']:.2f} | {100 * t['new']['half_mrr']:.2f} | {100 * t['h1']:.1f} / {100 * t['h3']:.1f} / {100 * t['h10']:.1f} | {r['best_epoch']} | {r['epochs']} |" if r else f"| {u} | not finished yet | | | | |")
    for u in units:
        o = [u.replace("_released_", x) for x in ("_strict_", "_yesterday_")]
        if "_released_" in u and all(x in M for x in [u] + o):
            out.append(f"\n{u.split('_released_')[0]}: the question list is worth {M[u] - max(M[x] for x in o):+.2f} MRR{' on new entities' if '_own_' in u else ''}, against the better of the two arms without it.")
    out.append("\nPublished for new entities (their Table 1): TransFIR 16.87, LogCL 13.54, RE-GCN 11.75 (RE-GCN does not see the list).")
    ev.atomic_write_bytes(os.path.join(WORK, "report.md"), "\n".join(out).encode())


if MODE == "setup":
    setup()
elif MODE == "preflight":
    if DEVICE == "cuda":
        (torch.ones(8, 8, device="cuda") @ torch.ones(8, 8, device="cuda")).sum().item()   # fails here if torch does not support the GPU
    store(); ev.transfir_preflight(REPO, folder(sys.argv[2]), NAMES, sys.argv[2] == "own", ev.log, DEVICE)
elif MODE == "run":
    sys.exit(run(sys.argv[2]))
elif MODE == "report":
    report(sys.argv[2:])
