"""Builds a CognTKE notebook with score dumps by patching the delivered cogntke_seed2_molab.py, because
the original builder chain depends on old scratch files. Each patch must match exactly once.
Usage: python3 build_cogn_dump_from_nb.py OUT SEED DATASETS(comma) PREFIX TIMES_TEXT"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT, SEED, DATASETS, PREFIX, TIMES = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4], sys.argv[5]
TITLE = f"CognTKE reproduction with score dumps, seed {SEED}: {', '.join(DATASETS)}"
nb = open(os.path.join(HERE, "cogntke_seed2_molab.py")).read()
OLD_TITLE = "CognTKE reproduction, seed 2: ICEWS14"


def rep(a, b, n=1):
    global nb
    c = nb.count(a)
    assert c == n, (c, a[:80])
    nb = nb.replace(a, b)


rep(open("work/dglcheck/prof/lib_cogn.v1.py").read(), open(os.path.join(HERE, "lib_cogn.py")).read())
rep(open(os.path.join(HERE, "cogn_run_cells.txt")).read().rstrip("\n").split('@app.cell\ndef _(CFG, DONE, STORE, ev, mo):')[0],
    open(os.path.join(HERE, "cogn_dump_run_cells.txt")).read().split('@app.cell\ndef _(CFG, DONE, STORE, ev, mo):')[0])
rep(OLD_TITLE, TITLE, 2)
rep("on ICEWS14 with seed 2.", f"on {', '.join(DATASETS)} with seed {SEED}.")
i = nb.index("    Only ICEWS14: CognTKE builds"); j = nb.index("    The release does not start as published")
nb = nb[:i] + f"""    **Score dump.** At every new best validation epoch the notebook saves, for each valid and test question, the
    question itself and CognTKE's 100 highest-scoring entities with their scores (`arrays/*_best.npz`). Only our
    offline analysis reads it; it does not change training or evaluation. At the end the notebook checks that the
    saved dump is from the reported best epoch.

    **Time.** {TIMES}

""" + nb[j:]
rep("""    CFG = dict(datasets=['ICEWS14'], seed=2, prefix="cogntke_seed2")""",
    f"""    CFG = dict(datasets={DATASETS!r}, seed={SEED}, prefix="{PREFIX}")""")
rep("""prefix="cogntke_seed2_smoke")""", f"""prefix="{PREFIX}_smoke")""")
rep("cogntke_seed2/", f"{PREFIX}/", nb.count("cogntke_seed2/"))
assert "seed 2" not in nb.replace(TITLE, "") or SEED == 2, [l for l in nb.splitlines() if "seed 2" in l][:5]
open(OUT, "w").write(nb)
print("written", OUT, len(nb.splitlines()), "lines")
