exec(open("validate.py").read().split("# planted features per size")[0])
import time
t=time.time(); P = wc.chess_pool_keys(DS, np.arange(len(DS.pool["block"])), tuple(wc.SQ_MAPS)); tk_=time.time()-t
n_pool=len(DS.pool["block"]); n_test=len(T["block"])
EV = ev_from({s: np.full(len(tk), 0.3) for s in sizes})
out = {"pool_items": n_pool, "test_items": n_test, "keys_s_per_Mitem": tk_ / n_pool * 1e6}
for name in ("orbit", "closure", "diversity", "holonomy", "popper"):
    t=time.time(); getattr(wc, "t_" + name)(ctx, DS, EV, sizes, vsize); out[name] = time.time()-t
print(out)
