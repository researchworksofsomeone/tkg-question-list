"""Figure 2. List model (seed 0) minus history-only rerun (all FreqDiff seeds), with and without the list: 17 pairs. Point: mean over the rerun's seeds; bar: lowest to highest 95% day-block limit over those seeds."""
import re, collections, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Serif", "pdf.fonttype": 42, "font.size": 7.5})
INK, MUT, BLUE, ORG = "#1a1a19", "#5f5e58", "#2A78D6", "#EB6834"
L = ""
num = r"([+-][\d.]+)(?: \[([+-]?[\d.]+), ([+-]?[\d.]+)\])?"
P = collections.OrderedDict()
for fn in (L + "experiments/question_list/PAIRS13.txt", L + "results/PAIRS17_INTERVALS.txt"):
    for l in open(fn):
        m = re.match(r"(ICEWS\S+|GDELT)\s+(LogCL|Re-Temp|DyHist)\s+- (\w+)(?: (\S+))?.*?\| list " + num + r".*?\| no list " + num, l)
        if m: P.setdefault((m[1], m[2], m[3].lower()), []).append((m[4], fn[-8:-4], [None if g is None else float(g) for g in m.groups()[4:]]))

import importlib.util, io, contextlib
sp = importlib.util.spec_from_file_location("po", L + "experiments/question_list/published_order.py"); po = importlib.util.module_from_spec(sp)
with contextlib.redirect_stdout(io.StringIO()): sp.loader.exec_module(po)
PN = {"cogntke": "CognTKE", "freqdiff": "FreqDiff", "nadex": "NADEx"}; pf = 0
O = [(b, d, m) for b in ("cogntke", "freqdiff", "nadex") for d in ("ICEWS14", "ICEWS18", "ICEWS05-15", "GDELT") for m in ("LogCL", "Re-Temp", "DyHist") if (d, m, b) in P]
assert len(O) == 17
fig, a = plt.subplots(figsize=(3.25, 2.85)); y = 0; T = []; last = None; flips = 0
for b, d, m in O:
    v = [r for r in P[d, m, b]]
    if any(r[2][1] is not None for r in v): v = [r for r in v if r[2][1] is not None]  # one saved seed instead of the mean
    if b != last:
        y += .0 if last is None else .35
        a.text(-19.8, y, "minus " + {"cogntke": "CognTKE", "freqdiff": "FreqDiff", "nadex": "NADEx"}[b], fontsize=7.6, weight="bold", va="center", color=INK); y += 1; last = b
    R = []
    for j, c, mk in ((0, BLUE, "o"), (3, ORG, "D")):
        x = sum(r[2][j] for r in v) / len(v); R.append(x)
        if v[0][2][j + 1] is not None: a.plot([min(r[2][j + 1] for r in v), max(r[2][j + 2] for r in v)], [y, y], color=c, lw=1.1, solid_capstyle="butt", zorder=3)
        a.plot([x], [y], mk, ms=4.0 if mk == "o" else 3.5, color=c, mec="white", mew=.5, zorder=4)
    q = po.L[m, d][0] - po.P[PN[b]][d]; pf += q > 0 > po.L[m, d][1] - po.P[PN[b]][d]
    a.plot([q, q], [y - .36, y + .36], color="#6b6a64", lw=1.5, solid_capstyle="butt", zorder=5)
    a.plot([min(R), max(R)], [y, y], color="#dcdad2", lw=.7, zorder=1); flips += R[0] * R[1] < 0
    print(b, d, m, "%.2f %.2f" % tuple(R)); T.append((y, f"{m}, {d}")); y += 1
assert (flips, pf) == (11, 7)
for yy, t in T: a.text(-8.1, yy, t, fontsize=7.2, ha="right", va="center", color=INK)
a.axvline(0, color=INK, lw=.7, zorder=2); a.set_ylim(y - .3, -.7); a.set_xlim(-8, 16); a.set_yticks([]); a.set_xticks([-5, 0, 5, 10, 15], ["\u22125", "0", "5", "10", "15"])
a.tick_params(length=2, width=.5, labelsize=7.2); a.set_xlabel("difference in MRR (question-list $-$ history-only)", fontsize=7.6, labelpad=1.5)
for s in ("top", "right", "left"): a.spines[s].set_visible(False)
a.spines["bottom"].set_linewidth(.5)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="D", ls="", color=ORG, ms=3.6, label="without list"), Line2D([], [], marker="o", ls="", color=BLUE, ms=4.2, label="with list"), Line2D([], [], marker="|", ls="", color="#6b6a64", ms=6, mew=1.5, label="with list, published baseline")], loc="upper left", bbox_to_anchor=(-.012, 1.01), ncol=3, frameon=False, fontsize=7.0, handletextpad=.05, columnspacing=.7)
fig.subplots_adjust(left=.335, right=.995, top=.925, bottom=.125)
fig.savefig("fig_order.pdf"); fig.savefig("fig_order.png", dpi=230)
