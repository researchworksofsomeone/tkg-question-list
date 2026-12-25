"""Corrected ICEWS benchmarks: one row per event (run log #175). usage: release_onecopy.py OUT_DIR
Each folder: train/valid/test.txt (one copy kept), valid_filter/test_filter.txt (every true fact of the day, dropped copies included),
entity2id, relation2id, stat. The rows equal the ones used in our experiments (DATASET_one)."""
import numpy as np, os, shutil, sys, json, hashlib
B, OUT = "work/nng/work/data/raw/data/", sys.argv[1]; info = {}
rd = lambda f: np.loadtxt(f, dtype=np.int64)[:, :4]
w = lambda f, a: np.savetxt(f, a[np.lexsort((a[:, 2], a[:, 1], a[:, 0], a[:, 3]))], fmt="%d", delimiter="\t")
for ds in ("ICEWS14s", "ICEWS18", "ICEWS05-15"):
    D, O = B + ds + "/", f"{OUT}/{ds.rstrip('s')}_one/"; os.makedirs(O, exist_ok=True)
    nm = [l.rstrip("\n").split("\t")[0].replace(" ", "_") for l in open(D + "relation2id.txt", encoding="utf-8")]; ix = nm.index
    sym = [ix(x) for x in ("Consult", "Engage_in_negotiation", "Sign_formal_agreement", "Discuss_by_telephone", "Meet_at_a_'third'_location")]
    sw = {ix("Host_a_visit"): ix("Make_a_visit"), ix("Receive_deployment_of_peacekeepers"): ix("Provide_military_protection_or_peacekeeping")}
    for f in ("entity2id.txt", "relation2id.txt", "stat.txt"): shutil.copyfile(D + f, O + f)
    info[ds] = {}
    for n in ("train", "valid", "test"):
        a, b = np.unique(rd(D + n + ".txt"), axis=0), rd(B + ds + "_one/" + n + ".txt"); w(O + n + ".txt", b)
        if n != "train":
            c = [a, b]
            for h, m in sw.items(): x = a[a[:, 1] == h]; c.append(np.c_[x[:, 2], np.full(len(x), m), x[:, 0], x[:, 3]])
            x = a[np.isin(a[:, 1], sym)]; c.append(x[:, [2, 1, 0, 3]]); full = np.unique(np.concatenate(c), axis=0); w(O + n + "_filter.txt", full)
        # checks: same days, no event left twice, every kept row is a real fact or its mirror
        assert len(np.unique(a[:, 3])) == len(np.unique(b[:, 3])) and len(np.unique(b, axis=0)) == len(b)
        S = {tuple(x) for x in b.tolist()}; left = sum((o, r, s, t) in S for s, r, o, t in b[np.isin(b[:, 1], sym)].tolist() if s != o); assert left == 0 and not np.isin(b[:, 1], list(sw)).any()
        A = {tuple(x) for x in a.tolist()}; inv = {m: h for h, m in sw.items()}
        real = sum((s, r, o, t) in A or (r in sym and (o, r, s, t) in A) or (r in inv and (o, inv[r], s, t) in A) for s, r, o, t in b.tolist()); assert real == len(b)
        info[ds][n] = dict(rows_before=len(a), rows_after=len(b), removed_percent=round(100 * (1 - len(b) / len(a)), 1), sha256=hashlib.sha256(open(O + n + ".txt", "rb").read()).hexdigest()[:16])
    print(ds, {k: (v["rows_before"], v["rows_after"], v["removed_percent"]) for k, v in info[ds].items()})
json.dump(info, open(OUT + "/sizes.json", "w"), indent=1)
