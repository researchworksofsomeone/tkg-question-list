"""Witness-age law (#110). Fit m3(age): mean reciprocal rank of W3 questions as a function of the age of the most recent
same-triple witness, on ICEWS05-15 (10 years of history, our learner, quick config). Then predict, with no ICEWS14
data, the test-MRR gain from giving ICEWS14 its 2005-2013 history: each question that becomes W3 only through old
facts gets m3(its witness age); all other questions keep their plain-run RR. Compare with the measured gain."""
import sys, types, numpy as np
from collections import defaultdict
ev = types.ModuleType("ev"); exec(compile(open("work/dglcheck/lh/evlib.py").read(), "evlib", "exec"), ev.__dict__)
raw = "work/dglcheck/lh/data/raw"
BINS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

def questions_and_age(D):
    """Test questions in the stream order of run_dataset, with witness level and W3 age, from all facts before t."""
    NR = D["NR"]
    allf = np.vstack([ev.with_inverse(D["splits"][k], NR) for k in ("train", "valid", "test")])
    te = ev.with_inverse(D["splits"]["test"], NR)
    te = te[np.argsort(te[:, 3], kind="stable")]
    allf = allf[np.argsort(allf[:, 3], kind="stable")]
    last, nb, seen = {}, defaultdict(set), set()
    i, lev, age = 0, [], []
    for s, r, o, t in te:
        while i < len(allf) and allf[i, 3] < t:
            S, R, O, T = map(int, allf[i]); last[(S, R, O)] = T; nb[S].add(O); seen.update((S, O)); i += 1
        s, r, o, t = int(s), int(r), int(o), int(t)
        if (s, r, o) in last:
            lev.append(3); age.append(t - last[(s, r, o)])
        else:
            lev.append(2 if o in nb[s] else (1 if any(o in nb[x] for x in nb[s]) else (0 if o in seen else -1))); age.append(-1)
    return te, np.array(lev), np.array(age)

def curve(rr, lev, age):
    m = lev == 3
    idx = np.digitize(age[m], BINS) - 1
    out = {}
    for b in range(len(BINS) - 1):
        k = idx == b
        if k.sum() >= 30:
            out[b] = (float(rr[m][k].mean()), int(k.sum()))
    return out

def m3_of(age, C):
    b = np.digitize(age, BINS) - 1
    keys = np.array(sorted(C)); vals = np.array([C[k][0] for k in keys])
    return vals[np.clip(np.searchsorted(keys, b), 0, len(keys) - 1)]

if __name__ == "__main__":
    A05 = np.load("work/dglcheck/lh/age/rr_ICEWS05-15.npz")
    D05 = ev.load_dataset(raw, "ICEWS05-15")
    te05, lev05, age05 = questions_and_age(D05)
    rr05 = A05["test_full"]; assert len(rr05) == len(te05)
    C05 = curve(rr05, lev05, age05)
    print("ICEWS05-15 m3(age) [age bin start, MRR, n]:")
    for b, (v, n) in C05.items(): print(f"  >= {BINS[b]:5d} d  {100*v:6.2f}  n={n}")
    D14 = ev.load_dataset(raw, "ICEWS14"); DLH = ev.load_dataset(raw, "ICEWS14-LH")
    te14, lev14, age14 = questions_and_age(D14); teLH, levLH, ageLH = questions_and_age(DLH)
    assert len(te14) == len(teLH) and (te14[:, :3] == teLH[:, :3]).all()
    rr14 = np.load("work/dglcheck/lh/age/rr_ICEWS14.npz")["test_full"]
    C14 = curve(rr14, lev14, age14)
    print("ICEWS14 (plain) m3(age):", {BINS[b]: round(100 * v, 2) for b, (v, n) in C14.items()})
    common = [b for b in C14 if b in C05]
    w = np.array([C14[b][1] for b in common])
    scale = np.sum(w * np.array([C14[b][0] for b in common])) / np.sum(w * np.array([C05[b][0] for b in common]))
    conv = (lev14 != 3) & (levLH == 3)
    print(f"converted to W3 by old facts: {conv.sum()} of {len(conv)} ({100*conv.mean():.1f}%), from levels",
          {k: int(((lev14 == k) & conv).sum()) for k in (2, 1, 0, -1)}, "median age (days)", int(np.median(ageLH[conv])))
    for name, sc in (("raw 05-15 curve", 1.0), (f"05-15 curve rescaled to ICEWS14 on overlapping ages (x{scale:.3f})", scale)):
        pred = rr14.copy(); pred[conv] = sc * m3_of(ageLH[conv], C05)
        print(f"  prediction [{name}]: {100*rr14.mean():.2f} -> {100*pred.mean():.2f} (gain {100*(pred.mean()-rr14.mean()):+.2f})")
    fixed = rr14.copy(); fixed[conv] = np.mean(rr14[lev14 == 3])
    print(f"  fixed-m3 (Identity-1 style) projection, W3 conversions only: gain {100*(fixed.mean()-rr14.mean()):+.2f}")
    try:
        rrLH = np.load("work/dglcheck/lh/age/rr_ICEWS14-LH.npz")["test_full"]
        print(f"  MEASURED: {100*rr14.mean():.2f} -> {100*rrLH.mean():.2f} (gain {100*(rrLH.mean()-rr14.mean()):+.2f}); "
              f"on converted questions: plain {100*rr14[conv].mean():.2f}, LH {100*rrLH[conv].mean():.2f}, "
              f"predicted {100*scale*m3_of(ageLH[conv], C05).mean():.2f}; non-converted change {100*(rrLH[~conv].mean()-rr14[~conv].mean()):+.2f}")
    except FileNotFoundError:
        print("  (ICEWS14-LH per-question arrays not ready yet)")
