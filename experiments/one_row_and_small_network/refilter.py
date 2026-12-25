"""Rescore the saved one-copy networks with every true fact of the day filtered, including the dropped copies (run log #171).
usage: refilter.py ARM SEED OUT   env as jointds.py, DS must end in _one"""
import sys, os
p = "experiments/one_row_and_small_network/jointds.py"; s = open(p).read(); assert os.environ["DS"].endswith("_one")
i, j = s.index("CHUNK = int("), s.index("N.load_state_dict(best[2])"); new = '''
N = Net(); N.load_state_dict(torch.load(OUT + ".pt"))
o0 = {k: np.load(OUT + f) for k, f in (("valid", ".rr.npy"), ("test", ".test_rr.npy"))}
chk = 100 * abs(score(N, n1, n2).mean() - o0["valid"].mean()); assert chk < 1e-3, chk
B_, base = "work/nng/work/data/raw/data/", DS[:-4]; nm = [l.rstrip("\\n").split("\\t")[0].replace(" ", "_") for l in open(B_ + base + "/relation2id.txt")]
sw = {nm.index("Host_a_visit"): nm.index("Make_a_visit"), nm.index("Receive_deployment_of_peacekeepers"): nm.index("Provide_military_protection_or_peacekeeping")}
sy = [nm.index(x) for x in ("Consult", "Engage_in_negotiation", "Sign_formal_agreement", "Discuss_by_telephone", "Meet_at_a_'third'_location")]
T2 = {k: set(v) for k, v in truth.items()}
for f_ in ("valid", "test"):
    a_ = np.loadtxt(B_ + base + "/" + f_ + ".txt", dtype=np.int64)[:, :4]; x_ = np.searchsorted(ut, a_[:, 3]); assert (ut[x_] == a_[:, 3]).all(); a_[:, 3] = x_
    for s_, r_, o_, t_ in a_.tolist():
        for h, r, t in ([(s_, r_, o_)] + ([(o_, r_, s_)] if r_ in sy else []) + ([(o_, sw[r_], s_)] if r_ in sw else [])):
            for k, v in (((h, r, t_), t), ((t, r + NR, t_), h)):
                if k in T2: T2[k].add(v)
nw = sum(len(v) for v in T2.values()) - sum(len(v) for v in truth.values()); truth = {k: sorted(v) for k, v in T2.items()}
R_ = {}
for k, a, b in (("valid", n1, n2), ("test", n2, len(Q))):
    r = score(N, a, b); assert (r >= o0[k] - 1e-9).all(); np.save(OUT + f".{k}_rr_fix.npy", r); R_[k] = (100 * o0[k].mean(), 100 * r.mean(), 100 * (r > o0[k] + 1e-9).mean())
print("==", DS, ARM, sys.argv[1], "answers added", nw, "|", " | ".join("%s %.2f -> %.2f (%.1f%% of ranks improve)" % ((k,) + v) for k, v in R_.items()))
'''
exec(compile(s[:i] + new, "refilter_src", "exec"))
