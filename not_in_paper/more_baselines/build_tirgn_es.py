"""Early-stopping versions of the 9 TiRGN notebooks (Dec 22). TiRGN's main.py trains 500 epochs with no early stop;
measured on molab that is ~12.5 min/epoch on ICEWS05-15 (~4 days). Here training stops once raw validation MRR has
not improved for PATIENCE=20 epochs (validation only, never test), then the best-validation weights are tested, as in
their final test. Same bucket folder and checkpoint names, so a run in progress resumes and, if it is already past
best_epoch + 20, stops at once and goes to the final test. Output: not_in_paper/notebooks/tirgn_<g>_seed<k>_es_molab.py"""
import re
ROOT = "not_in_paper/notebooks"
A = '''    while not st["done"] and st["epoch"] < a.n_epochs:
        epoch = st["epoch"]
'''
B = '''    while not st["done"] and st["epoch"] < a.n_epochs:
        if st["best_epoch"] >= 1 and st["epoch"] - st["best_epoch"] > TIRGN_PATIENCE:   # early stop on VALID only
            log(f"    TiRGN {ds}: early stop before epoch {st['epoch']}: raw valid MRR has not improved for "
                f"{st['epoch'] - 1 - st['best_epoch']} epochs (best {st['best_mrr']:.4f} at epoch {st['best_epoch']}, "
                f"patience {TIRGN_PATIENCE}); testing the best-validation weights")
            break
        epoch = st["epoch"]
'''
C = "def run_tirgn(repo, shims, ds, seed, log, ck, device, n_epochs=None, every_min=10, dump_k=100, epoch_cb=None):\n"
D = ("TIRGN_PATIENCE = 20   # epochs without a raw-valid improvement before stopping (main.py has none; 500 epochs ~4 days)\n\n\n" + C)
for g in ("small", "i18", "i0515"):
    for k in (0, 1, 2):
        s = open(f"{ROOT}/tirgn_{g}_seed{k}_molab.py").read()
        for a, b in ((A, B), (C, D)):
            assert s.count(a) == 1, (g, k, a[:50]); s = s.replace(a, b)
        assert s.count("TiRGN runs 500 epochs") <= 1
        s = s.replace("TiRGN runs 500 epochs.", "TiRGN would run 500 epochs; this version stops once raw validation MRR has not improved for 20 epochs, then tests the best-validation weights.")
        out = f"{ROOT}/tirgn_{g}_seed{k}_es_molab.py"
        open(out, "w").write(s); print("built", out)
