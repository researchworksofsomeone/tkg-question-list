"""Builds CognTKE ICEWS05-15 notebooks for extra seeds with a 30-epoch schedule, by patching the delivered seed-0
notebook (which ran cleanly on molab). CognTKE has no learning-rate schedule (main.py loops `for epoch in
range(opts.epochs)` with a fixed optimiser), so epochs 1-20 of a 30-epoch run are exactly the README run; the report
gives both the README result (best valid epoch <= 20) and the extended one (best valid epoch <= 30).
Usage: python3 build_cogn0515_seeds.py SEED OUT"""
import re, sys
SRC = "notebooks/cogntke_0515_seed0_molab.py"
SEED, OUT = int(sys.argv[1]), sys.argv[2]
nb = open(SRC).read()
P = f"cogntke_0515_seed{SEED}"


def rep(a, b, n=1):
    global nb
    c = nb.count(a)
    assert c == n, (c, a[:90])
    nb = nb.replace(a, b)


rep("CognTKE reproduction with score dumps, seed 0: ICEWS05-15", f"CognTKE reproduction with score dumps, seed {SEED}: ICEWS05-15 (README 20 epochs + extended to 30)", 2)
rep("on ICEWS05-15 with seed 0. The command is the one in the authors' README (3 layers, window 15, batch 128, half\n    precision, 20 epochs).",
    f"on ICEWS05-15 with seed {SEED}. The command is the one in the authors' README (3 layers, window 15, batch 128, half\n"
    f"    precision), run for 30 epochs instead of 20. CognTKE has no learning-rate schedule, so epochs 1 to 20 are exactly the\n"
    f"    README run; the report gives the README result (best validation epoch among 1-20) and the extended result (best\n"
    f"    validation epoch among 1-30). Reason for the extension: on seed 0 the best validation epoch was the last one (20).")
i = nb.index("    **Time.** Not yet measured"); j = nb.index("    The release does not start as published")
nb = nb[:i] + ("    **Time (measured).** Seed 0 on molab took about 42 minutes per epoch on ICEWS05-15 (training, validation and test),\n"
               "    so 30 epochs take about 21 to 22 hours, plus about 10 minutes of setup. The log prints the minutes of every epoch.\n\n") + nb[j:]
rep("`hf://buckets/<bucket>/cogntke_0515_seed0/`", f"`hf://buckets/<bucket>/{P}/`")
rep("""    CFG = dict(datasets=['ICEWS05-15'], seed=0, prefix="cogntke_0515_seed0")""",
    f"""    CFG = dict(datasets=['ICEWS05-15'], seed={SEED}, prefix="{P}")""")
rep("""    FD = dict(n_epochs=20, every_min=10)   # CognTKE: the README command's 20 epochs""",
    """    FD = dict(n_epochs=30, every_min=10, readme_epochs=20)   # README's 20 epochs, extended to 30 (no LR schedule)""")
rep('prefix="cogntke_0515_seed0_smoke")', f'prefix="{P}_smoke")')
# report: README (<=20) and extended (<=30) columns, both from the saved per-epoch history
old_hdr = """    _rows = ["| dataset | CognTKE, authors' ranking | CognTKE, ties counted half | share of test questions with ties | best epoch | CognTKE paper | ours (4 seeds) | FreqDiff reproduced (4 seeds) |",
             "|---|---|---|---|---|---|---|---|"]"""
new_hdr = """    _rows = ["| dataset | README 20 epochs: authors' ranking | README 20: ties half | README 20: best epoch | 30 epochs: authors' ranking | 30 epochs: ties half | 30 epochs: best epoch | share of test questions with ties | CognTKE paper | ours (4 seeds) | FreqDiff reproduced (4 seeds) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]"""
rep(old_hdr, new_hdr)
old_row = """            _rows.append(f"| {_n} | {100 * _r['test']['MRR']:.2f} | {100 * _r['ties_half']['test']['MRR']:.2f} | "
                         f"{100 * _r['ties_half']['test']['tied_share']:.1f}% | {_r['best_epoch']} | {PAPER.get(_n, '-')} | "
                         f"{OURS.get(_n, '-')} | {FDR.get(_n, '-')} |")"""
new_row = """            _H20 = [h for h in _r["history"] if int(h["epoch"]) <= FD_README]
            _b20 = max(_H20, key=lambda h: h["v_mrr"])                         # their rule: best validation MRR
            _b20h = max(_H20, key=lambda h: h["ties_half"]["valid"]["MRR"])
            _rows.append(f"| {_n} | {100 * _b20['t_mrr']:.2f} | {100 * _b20h['ties_half']['test']['MRR']:.2f} | {int(_b20['epoch'])} | "
                         f"{100 * _r['test']['MRR']:.2f} | {100 * _r['ties_half']['test']['MRR']:.2f} | {_r['best_epoch']} | "
                         f"{100 * _r['ties_half']['test']['tied_share']:.1f}% | {PAPER.get(_n, '-')} | "
                         f"{OURS.get(_n, '-')} | {FDR.get(_n, '-')} |")"""
rep(old_row, new_row)
rep("""            _rows.append(f"| {_n} | not run yet | | | | {PAPER.get(_n, '-')} | {OURS.get(_n, '-')} | {FDR.get(_n, '-')} |")""",
    """            _rows.append(f"| {_n} | not run yet | | | | | | | {PAPER.get(_n, '-')} | {OURS.get(_n, '-')} | {FDR.get(_n, '-')} |")""")
rep("""    REPORT = (f"# CognTKE reproduction, seed {CFG['seed']} (test, time-aware filtered MRR x100)\\n\\n" + "\\n".join(_rows) + "\\n")""",
    """    REPORT = (f"# CognTKE reproduction, seed {CFG['seed']}, ICEWS05-15 (test, time-aware filtered MRR x100)\\n\\n"
              "README 20 epochs = best validation epoch among epochs 1-20 of this run (identical to a 20-epoch run: CognTKE "
              "has no learning-rate schedule). 30 epochs = best validation epoch among 1-30; the score dump is from that epoch.\\n\\n"
              + "\\n".join(_rows) + "\\n")""")
# the report cell needs FD_README: define it next to REPORT from the config cell's value
rep("""    PAPER = {"ICEWS14": 46.06, "ICEWS18": 35.24, "ICEWS05-15": 53.13}""",
    """    FD_README = 20   # the README's number of epochs
    PAPER = {"ICEWS14": 46.06, "ICEWS18": 35.24, "ICEWS05-15": 53.13}""")
assert "cogntke_0515_seed0" not in nb, [l for l in nb.splitlines() if "cogntke_0515_seed0" in l][:3]
open(OUT, "w").write(nb)
print("written", OUT, len(nb.splitlines()), "lines")
