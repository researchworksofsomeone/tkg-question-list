"""Figure 3. (a) TransFIR with and without the question list beside RE-GCN, emerging entities, three-seed means with 95% day-block intervals.
(b) Gain from the question list on shared questions, original against one-row data, three-seed means (experiments/three_seeds/three_seeds.py). Values: Tables 17 and 12 of the paper."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "Liberation Serif", "pdf.fonttype": 42, "font.size": 8})
INK, MUT, BLUE, ORG, GRY = "#1a1a19", "#5f5e58", "#2A78D6", "#EB6834", "#4a4943"
fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 1.72), gridspec_kw=dict(width_ratios=[1, 1.12]))
E = {"ICEWS14": [(17.41, 15.78, 19.11), (11.16, 10.04, 12.34), (8.65, 7.85, 9.48)], "ICEWS18": [(12.98, 12.17, 13.85), (10.20, 9.63, 10.82), (8.92, 8.46, 9.40)]}
N = [("TransFIR, with list", BLUE, "o", 5), ("RE-GCN", GRY, "s", 4.4), ("TransFIR, without list", ORG, "D", 4.3)]; y = 0
for d, R in E.items():
    a.text(-.52, y + 1, d, transform=a.get_yaxis_transform(), fontsize=8.2, weight="bold", va="center", ha="center", rotation=90, color=INK)
    for (n, c, m, s), (v, l, h) in zip(N, R):
        a.plot([l, h], [y, y], color=c, lw=1.4, solid_capstyle="butt"); a.plot([v], [y], m, ms=s, color=c, mec="white", mew=.5, zorder=4)
        a.text(h + .25, y, f"{v:.2f}", va="center", fontsize=7.8, color=INK); a.text(-.02, y, n, transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=7.8, color=INK); y += 1
    y += .55
a.set_ylim(y - .95, -.6); a.set_xlim(7, 22.5); a.set_xticks([8, 12, 16, 20]); a.set_xlabel("test MRR on emerging entities", fontsize=8, labelpad=1.5)
a.set_title("(a) Order of TransFIR and RE-GCN", fontsize=8.4, weight="bold", loc="left", x=-.55, pad=13)
G = [("LogCL, ICEWS14", 5.00, .58, "88% [81, 96]"), ("Re-Temp, ICEWS14", 5.14, .78, "85% [80, 89]"), ("DyHist, ICEWS14", 4.40, 1.31, "70% [64, 77]"), ("TransFIR, ICEWS14", 3.97, .19, "95% [86, 105]"),
     ("TransFIR, ICEWS18", 1.33, -.25, "119% [107, 133]"), ("Re-Temp, ICEWS18", 3.36, .81, "76% [73, 78]"), ("LogCL, ICEWS18", 3.74, 1.55, "58% [54, 63]")]
for y, (n, o, r, t) in enumerate(G):
    b.plot([r, o], [y, y], color="#cfcdc4", lw=1.6, zorder=1, solid_capstyle="butt"); b.plot([o], [y], "o", ms=4.8, color=BLUE, mec="white", mew=.5, zorder=3); b.plot([r], [y], "o", ms=4.8, mfc="white", mec=BLUE, mew=1.2, zorder=4)
    b.text(-.02, y, n, transform=b.get_yaxis_transform(), ha="right", va="center", fontsize=7.8, color=INK); b.text(5.5, y, t, va="center", fontsize=7.8, color=INK)
b.text(5.5, -1.0, "removed", fontsize=7.8, va="center", color=MUT)
b.set_ylim(6.6, -.6); b.set_xlim(-.5, 8.4); b.set_xticks([0, 1, 2, 3, 4, 5]); b.set_xlabel("gain from the question list (MRR, shared questions)", fontsize=8, labelpad=1.5, x=.36); b.axvline(0, color=INK, lw=.6, zorder=0)
b.set_title("(b) Gain before and after deduplication", fontsize=8.4, weight="bold", loc="left", x=-.36, pad=13)
b.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=4.6, label="original"), Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=1.2, ms=4.6, label="one row per event")], loc="lower left", bbox_to_anchor=(-.06, .955), ncol=2, frameon=False, fontsize=7.6, handletextpad=.1, columnspacing=.6, borderpad=.1)
for x in (a, b):
    x.set_yticks([]); x.tick_params(length=2, width=.5, labelsize=7.6)
    for s in ("top", "right", "left"): x.spines[s].set_visible(False)
    x.spines["bottom"].set_linewidth(.5)
b.spines["bottom"].set_bounds(-.5, 5.3)
fig.subplots_adjust(left=.196, right=.997, top=.845, bottom=.175, wspace=.44)
fig.savefig("fig_two.pdf"); fig.savefig("fig_two.png", dpi=200)
