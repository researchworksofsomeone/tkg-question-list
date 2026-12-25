"""One ICEWS14 test evaluation of saved joint.py weights (run log #164). usage: jointtest.py ARM SEED WEIGHTS OUT [check]
The question groups, list features and past counters are extended over the test days; nothing is trained."""
import sys, numpy as np, torch
F_ = "experiments/one_row_and_small_network/"; sys.path.insert(0, F_)
ARM_, SEED_, W_, OUT_ = sys.argv[1:5]; CHECK = "check" in sys.argv
src = open(F_ + "joint.py").read(); src = src[:src.index('if __name__ == "__main__":')]
def sub(a, b, n=1):
    global src; assert src.count(a) == n, (a, src.count(a)); src = src.replace(a, b)
sub('np.load("work/fs/qset14.npz")', 'np.load("work/fs/qsetT_ICEWS14s.npz")'); sub("while i < n2:", "n3 = len(Q)\nwhile i < n3:"); sub("while j < n2 and", "while j < n3 and"); sub("np.zeros((n2, 5)", "np.zeros((n3, 5)")
sub("def valid(N):\n    rr = np.zeros(n2 - n1)", "def score(N, a, z_):\n    rr = np.zeros(z_ - a)"); sub("if i < n1: continue", "if i < a or i >= z_: continue"); sub("rr[k - n1]", "rr[k - a]")
sys.argv = ["joint", ARM_, SEED_, OUT_]; G_ = {"__name__": "joint_src"}; exec(compile(src, "joint_src", "exec"), G_); g = lambda k: G_[k]
N = g("Net")(); N.load_state_dict(torch.load(W_)); N.eval(); n1, n2, Q = g("n1"), g("n2"), g("Q")
v = g("score")(N, n1, n2); ref = np.load(W_[:-3] + ".rr.npy"); print("valid", 100 * v.mean(), "saved", 100 * ref.mean(), "max diff", abs(v - ref).max(), flush=True); assert abs(v - ref).max() < 1e-6 or abs(100 * (v.mean() - ref.mean())) < .02
if CHECK: sys.exit()
t = g("score")(N, n2, len(Q)); np.save(OUT_, t); print("==", ARM_, "seed", SEED_, "test %.2f" % (100 * t.mean()))
