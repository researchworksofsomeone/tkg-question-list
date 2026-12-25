"""Library parity of the FreqDiff test pass: our plain-PyTorch DGL / torch_scatter stand-in vs native DGL.

One trained checkpoint is tested with the authors' own --test path (through audit_lib.run_unit with K = 1, which
records every question's filtered and raw rank). All diffusion noise is drawn from one CPU generator with a fixed seed
and then moved to the device, so the two runs see identical noise whatever the device; dropout is off at test time.
So any difference between runs comes from the graph library and from floating-point order on the device.

Usage (each run in its own process):
  python dgl_parity.py MODE DEVICE CODE_DIR REPO SHIMS CKPT OUT.npz [DATASET SEED]
    MODE   shim | native   (native: the stand-in folder is NOT put on sys.path, so `import dgl` is the real DGL)
    DEVICE cuda | cpu"""
import os, sys, time
import numpy as np
mode, device, code_dir, repo, shims, ckpt, out = sys.argv[1:8]
DS = sys.argv[8] if len(sys.argv) > 8 else "ICEWS14"
SEED = int(sys.argv[9]) if len(sys.argv) > 9 else 1
assert mode in ("shim", "native") and device in ("cuda", "cpu")
sys.path.insert(0, code_dir)
import torch
if device == "cpu":
    os.environ["AUD_ALLOW_CPU"] = "1"
elif not torch.cuda.is_available():
    raise SystemExit("DEVICE=cuda but no GPU is visible")
_gen = torch.Generator().manual_seed(20261220)
_randn_like = torch.randn_like


def _shared_noise(x, *a, **k):      # identical noise on every device: drawn on the CPU, then moved
    return torch.randn(tuple(x.shape), generator=_gen, dtype=torch.float32).to(device=x.device, dtype=x.dtype)


torch.randn_like = _shared_noise
import ev_lib as ev, audit_lib as au
if mode == "native":
    import shutil
    _ns = os.path.join(os.path.dirname(os.path.abspath(out)), "_no_shims")   # the other stubs, but no dgl / torch_scatter
    shutil.rmtree(_ns, ignore_errors=True)
    shutil.copytree(shims, _ns, ignore=lambda d, names: [n for n in names if d == shims and n in ("dgl", "torch_scatter")])
    shims = _ns
if mode == "native" and device == "cpu":   # real DGL refuses the authors' device index -1 (the stand-in ignores it)
    sys.path.insert(0, shims)
    import dgl as _dgl
    _dto = _dgl.DGLGraph.to
    _dgl.DGLGraph.to = lambda self, dev, **k: _dto(self, "cpu" if isinstance(dev, int) and dev < 0 else dev, **k)
U = dict(model="freqdiff", ds=DS, seed=SEED, name=f"parity_{DS}_seed{SEED}_{mode}_{device}")
t0 = time.time()
arr = au.run_unit(U, ev, repo, shims, ckpt, print, K=1)
import dgl, torch_scatter
info = dict(mode=mode, device=device, torch=torch.__version__, dgl_file=dgl.__file__, dgl_version=getattr(dgl, "__version__", "stand-in"),
            scatter_file=torch_scatter.__file__, gpu=torch.cuda.get_device_name(0) if device == "cuda" else "")
if mode == "native":
    assert "shims" not in dgl.__file__ and "shims" not in torch_scatter.__file__, (dgl.__file__, torch_scatter.__file__)
else:
    assert os.path.abspath(shims) in os.path.abspath(dgl.__file__), dgl.__file__
np.savez(out, FR=arr["FR"][0], RR=arr["RR"][0], n=arr["n"], seconds=np.array(time.time() - t0),
         info=np.array(repr(info)))
print("PARITY_DONE", repr(info), "MRR", float(np.mean(1.0 / arr["FR"][0].astype(float))), flush=True)
