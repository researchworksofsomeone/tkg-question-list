import sys, numpy as np
exec(open("probe.py").read().split("def mrr")[0].replace("D = sys.argv[1]; LAM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1","D = sys.argv[1]; LAM = 0.03"))
cat = {"pair_seen_same_rel": [], "pair_seen_other_rel": [], "pair_unseen": [], "no_history": []}
for s, rh, o, t in te:
    h = hist(s, t)
    if len(h) == 0: k = "no_history"
    elif ((h[:, 2] == o) & (h[:, 1] == rh)).any(): k = "pair_seen_same_rel"
    elif (h[:, 2] == o).any(): k = "pair_seen_other_rel"
    else: k = "pair_unseen"
    sc = scores(s, rh, t, False)
    if sc is None: rr = 0.0
    else:
        filt = [x for x in truth[(s, rh, t)] if x != o]; sc = sc.copy(); sc[filt] = -1
        rr = 1 / (1 + (sc > sc[o]).sum() + ((sc == sc[o]).sum() - 1) / 2)
    cat[k].append(rr)
n = len(te)
for k, v in cat.items(): print(k, "share %.3f  MRR %.3f" % (len(v) / n, np.mean(v) if v else 0))
