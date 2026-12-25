"""Test score of saved strict weights (run log #164). usage: stricttest.py SEED WEIGHTS OUT"""
import sys, numpy as np, torch
F_ = "experiments/one_row_and_small_network/"; sys.path.insert(0, F_); S_, W_, OUT_ = sys.argv[1:4]
src = open(F_ + "listtest.py").read(); src = src[:src.index("seed(30); N = Net()")]; sys.argv = ["x", "strict", S_, OUT_]; exec(src)
N = Net(); N.load_state_dict(torch.load(W_)); N.eval(); sc = lambda ix: N(QT[ix], ix)
print("valid %.2f" % (100 * evaluate(sc, n1, n2).mean()), flush=True); r = evaluate(sc, n2, n3); np.save(OUT_, r); print("== strict seed", S_, "test %.2f" % (100 * r.mean()))
