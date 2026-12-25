"""CognTKE 05-15 seeds 1, 2: stop by themselves after the authors' 20 epochs (Dec 22). FD, and so the checkpoint name,
is unchanged, so the saved runs are continued. Output: notebooks/cogntke_0515_seed<k>_stop20_molab.py"""
R = "notebooks"
for k in (1, 2):
    s = open(f"{R}/cogntke_0515_seed{k}_molab.py").read()
    def rep(a, b, n=1):
        global s
        assert s.count(a) == n, (s.count(a), a[:70]); s = s.replace(a, b)
    rep("    return CFG, FD\n", "    CFG[\"stop_after\"] = min(20, FD[\"n_epochs\"])   # stop after the README's 20 epochs. FD stays as it was: it names the\n"
        "    # checkpoint folder, so the run saved in the bucket is continued and not restarted.\n    return CFG, FD\n")
    rep('ev.run_cogn(FD_REPO, SHIMS, name, FD["n_epochs"], seed,', 'ev.run_cogn(FD_REPO, SHIMS, name, CFG["stop_after"], seed,')
    rep("(README 20 epochs + extended to 30)", "(stops by itself after the README's 20 epochs)", 2)
    i = s.index("    precision), run for 30 epochs"); j = s.index("As in their code, the reported test number", i)
    s = s[:i] + ("    precision, 20 epochs). The notebook continues the run saved in the bucket and stops by itself after epoch 20.\n    ") + s[j:]
    i = s.index("    so 30 epochs take about 21"); j = s.index("The log prints the minutes", i)
    s = s[:i] + ("    so what is left takes " + ("under 45 minutes" if k == 1 else "under 1.5 hours") + ", plus about 10 minutes of setup. ") + s[j:]
    rep("30 epochs: authors' ranking | 30 epochs: ties half | 30 epochs: best epoch", "whole run: authors' ranking | whole run: ties half | whole run: best epoch")
    i = s.index('has no learning-rate schedule). 30 epochs'); j = s.index("\n", i)
    s = s[:i] + 'has no learning-rate schedule). This run stops after epoch 20, so both sets of columns agree.\\n\\n"' + s[j:]
    open(f"{R}/cogntke_0515_seed{k}_stop20_molab.py", "w").write(s); print("built", k)
