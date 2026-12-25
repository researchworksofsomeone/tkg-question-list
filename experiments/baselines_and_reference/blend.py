# Arbiter over experts, fitted on VALID (FreqDiff never trained on it, our arbiter neither), tested on TEST.
# Candidates per question: our candidate set  ∪  FreqDiff's top-K. Features: each expert's score and rank, presence
# flags, and the query-time cells that #64 says FreqDiff lacks (gap to query time, inside/outside its 64-event window).
# FreqDiff's score for the TRUE object is never used (only its top-500 list), so there is no label leak.
import sys, pickle, numpy as np, lightgbm as lgb
from collections import defaultdict
ns = {}
exec(compile(open("lib_core.py").read() + "\n" + open("lib_events.py").read(), "lib", "exec"), ns)
fd_dir_dump, cands_pkl = sys.argv[1], sys.argv[2]
KFD = int(sys.argv[3]) if len(sys.argv) > 3 else 50
D = ns["load_dataset"]("../regcn_data", "ICEWS14")
M = ns["EventCells"](D)
NE = M.NE
fd_dir, rg_dir = "../ext/FreqDiff/data/ICEWS14", "../regcn_data/data/ICEWS14s"
norm = lambda x: (x[1:-1] if len(x) > 1 and x[0] == x[-1] == '"' else x).replace('""', '"')
def names(p):
    return {int(l.rstrip("\r\n").split("\t")[1]): norm(l.rstrip("\r\n").split("\t")[0]) for l in open(p, encoding="utf-8")}
fe, fr, re_, rr_ = (names(f"{d}/{f}2id.txt") for d, f in ((fd_dir, "entity"), (fd_dir, "relation"), (rg_dir, "entity"), (rg_dir, "relation")))
rinv_e = {v: k for k, v in re_.items()}; rinv_r = {v: k for k, v in rr_.items()}
e_map = np.array([rinv_e[fe[i]] for i in range(len(fe))]); r_map = {i: rinv_r[n] for i, n in fr.items()}
NR = len(rr_)
_raw = np.unique(np.concatenate([np.loadtxt(f"{rg_dir}/{k}.txt", dtype=np.int64, usecols=3) for k in ("train", "valid", "test")]))
tix = {int(t): i for i, t in enumerate(_raw)}
C = pickle.load(open(cands_pkl, "rb"))

def load_fd(split):
    F = dict(np.load(f"{fd_dir_dump}/freqdiff_ICEWS14_{split}.npz"))   # into RAM once (npz members re-decompress on every access)
    idx = defaultdict(list)
    for i, ((s, r, o), t) in enumerate(zip(F["spo"], F["t"])):
        r2 = r_map[int(r) % NR] + (NR if int(r) >= NR else 0)
        idx[(int(e_map[s]), r2, int(e_map[o]), tix[int(t)])].append(i)
    return F, idx

FEAT = ["our_s", "our_in", "our_rk", "fd_s", "fd_in", "fd_rk", "fd_gap1", "log_gap_q", "in_win64", "in_hist",
        "log_dt_pair", "hist_len", "our_top_margin", "fd_top_margin"]
def build(split):
    F, idx = load_fd(split)
    rows, labels, groups, rr_ours, rr_fd, keys = [], [], [], [], [], []
    for (s, r, o, t, sel), osc in zip(C[f"{split}_cand"], C[f"{split}_cand_score"]):
        i = idx[(s, r, o, t)].pop(0)
        fix, fsc = e_map[F["ix"][i][:KFD]], F["sc"][i][:KFD]
        filt = M.truth[(s, r, t)] - {o}
        fdk = np.array([c not in filt for c in fix])
        fix, fsc = fix[fdk], fsc[fdk]
        cand = np.unique(np.concatenate([sel, fix]))
        n = len(cand)
        X = np.zeros((n, len(FEAT)), np.float32)
        pos = {c: j for j, c in enumerate(cand)}
        oj = np.array([pos[c] for c in sel], int)
        X[:, 0] = osc.min() - 1; X[oj, 0] = osc; X[oj, 1] = 1
        ork = np.empty(len(osc)); ork[np.argsort(-osc)] = np.arange(1, len(osc) + 1)
        X[:, 2] = np.log1p(1000); X[oj, 2] = np.log1p(ork)
        fj = np.array([pos[c] for c in fix], int)
        X[:, 3] = (fsc.min() if len(fsc) else 0) - 1; X[fj, 3] = fsc; X[fj, 4] = 1
        X[:, 5] = np.log1p(1000); X[fj, 5] = np.log1p(np.arange(1, len(fj) + 1))
        X[:, 6] = (fsc[0] - X[:, 3]) if len(fsc) else 0
        h = M.A[M.starts[s]:M.starts[s + 1]]; h = h[:np.searchsorted(h[:, 3], t)]
        X[:, 7] = np.log1p(t - h[-1, 3]) if len(h) else np.log1p(1e4)
        if len(h):
            X[:, 8] = np.isin(cand, h[-64:, 2]); X[:, 9] = np.isin(cand, h[:, 2])
            last = np.full(NE, 1e4); np.minimum.at(last, h[:, 2], t - h[:, 3]); X[:, 10] = np.log1p(last[cand])
        else:
            X[:, 10] = np.log1p(1e4)
        X[:, 11] = np.log1p(len(h))
        X[:, 12] = np.sort(osc)[-1] - (np.sort(osc)[-2] if len(osc) > 1 else 0)
        X[:, 13] = (fsc[0] - fsc[1]) if len(fsc) > 1 else 0
        y = (cand == o).astype(np.int8)
        rows.append(X); labels.append(y); groups.append(n)
        rr_ours.append(0.0 if o not in pos or o not in set(sel.tolist()) else 1.0 / (1 + (osc > osc[list(sel).index(o)]).sum()))
        rr_fd.append(1.0 / F["frank"][i]); keys.append((s, r, o, t))
    return rows, labels, groups, np.array(rr_ours), np.array(rr_fd), keys

def mrr_of(model, rows, labels, cols=None):
    out = []
    for X, y in zip(rows, labels):
        if not y.any(): out.append(0.0); continue
        Xa = X if cols is None else X[:, cols]
        sc = model.predict(Xa); v = sc[y == 1][0]
        out.append(1.0 / (1 + (sc > v).sum() + 0.5 * ((sc == v).sum() - 1)))
    return np.array(out)

Vr, Vy, Vg, _, _, _ = build("valid")
Tr, Ty, Tg, t_ours, t_fd, Tk = build("test")
print(f"test: ours {t_ours.mean():.4f} (our ranks only)  FreqDiff {t_fd.mean():.4f}  oracle {np.maximum(t_ours, t_fd).mean():.4f}"
      f"  union candidate recall {np.mean([y.any() for y in Ty]):.3f}")
arms = {"blend_all": list(range(len(FEAT))), "blend_scores_only": [0, 1, 2, 3, 4, 5, 6, 12, 13],
        "ours_plus_cells": [0, 1, 2, 7, 8, 9, 10, 11, 12], "fd_plus_cells": [3, 4, 5, 6, 7, 8, 9, 10, 11, 13]}
res = {}
for arm, cols in arms.items():
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=0, verbose=-1, n_jobs=2,
                       deterministic=True, force_row_wise=True)
    m.fit(np.vstack(Vr)[:, cols], np.concatenate(Vy), group=Vg)
    res[arm] = mrr_of(m, Tr, Ty, cols)
    print(f"  {arm:20s} test MRR {res[arm].mean():.4f}", flush=True)
J = np.load("../ev/joined_ICEWS14_test.npz", allow_pickle=True)
Qk = {tuple(map(int, q)): i for i, q in enumerate(J["Q"])}
ii = np.array([Qk[k] for k in Tk])
for lbl, m in (("outside window", J["win"][ii]), ("stale input", J["stale"][ii]), ("new pair", ~J["hist_ans"][ii] & ~J["nohist"][ii]),
               ("in-window", J["hist_ans"][ii] & ~J["win"][ii])):
    print(f"  {lbl:15s} n={m.sum():5d} ours {t_ours[m].mean():.4f}  FD {t_fd[m].mean():.4f}  blend {res['blend_all'][m].mean():.4f}")
np.savez("blend_result.npz", **res, ours=t_ours, fd=t_fd)
