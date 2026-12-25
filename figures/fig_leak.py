"""Figure 1. (a) one ICEWS14 test event and the eight entities asked as hosts that day; (b) MRR reduction without the question list, by question group (seed 0)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "Liberation Serif", "pdf.fonttype": 42, "font.size": 7.5})
INK, MUT, BLUE, ORG, GR = "#1a1a19", "#5f5e58", "#2A78D6", "#EB6834", "#A5A49D"
# values and 95% day-block limits of the earlier version of this figure (read back from its vector coordinates)
X0, S = 351.340615, 136.08 / 32.5
f = lambda v: (v - X0) / S
B = [("LogCL, ICEWS14", 19.3, 425.877359, 438.856075, -.5, 347.305818, 351.423876), ("Re-Temp, ICEWS14", 19.0, 424.485409, 438.16765, -.5, 347.803135, 350.843553),
     ("LogCL, ICEWS18", 13.4, 404.543996, 410.775053, .3, 351.531304, 353.46365), ("Re-Temp, ICEWS18", 12.8, 402.689072, 408.09397, -.2, 349.809261, 350.921729),
     ("Re-Temp, ICEWS05-15", 25.4, 454.618857, 460.555936, -.1, 349.931242, 351.566014)]
for b in B: print(b[0], b[1], [round(f(v), 2) for v in b[2:4]], b[4], [round(f(v), 2) for v in b[5:]])
fig = plt.figure(figsize=(6.75, 1.95))
a = fig.add_axes([0, 0, .59, 1]); a.set_xlim(0, 100); a.set_ylim(0, 48); a.axis("off")
def box(x, y, w, h, t, ec=GR, fc="white", fs=7.5, **k):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", ec=ec, fc=fc, lw=.8)); a.text(x + w / 2, y + h / 2 - .2, t, ha="center", va="center", fontsize=fs, color=INK, **k)
def arr(p, q, c=MUT): a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=c, lw=.8, shrinkA=0, shrinkB=0, mutation_scale=7))
a.text(1, 45.2, "(a) One event, two rows, two questions", fontsize=8.2, weight="bold", color=INK, va="center")
box(21, 37, 56, 5, "3 Dec 2014: João Lourenço visits Portugal", fc="#f3f2ee")
arr((38, 37), (24, 32.4)); arr((60, 37), (74, 32.4))
box(1, 27.2, 46, 5, "João Lourenço,  Make a visit,  Portugal"); box(51, 27.2, 46, 5, "Portugal,  Host a visit,  João Lourenço")
arr((24, 27.2), (24, 22.8)); arr((74, 27.2), (74, 22.8))
a.text(49, 24.9, "each row yields one test question", ha="center", va="center", fontsize=7, style="italic", color=MUT)
box(1, 17.6, 46, 5, "João Lourenço,  Make a visit,  ?", ec=BLUE, fc="#eaf2fc"); box(51, 17.6, 46, 5, "Portugal,  Host a visit,  ?", ec=BLUE, fc="#eaf2fc")
a.text(24, 13.4, "Rank of the answer (Portugal) under LogCL:", ha="center", va="center", fontsize=7.5, color=INK)
a.text(24, 9.6, "19 without the question list", ha="center", va="center", fontsize=7.5, color=INK)
a.text(24, 5.8, "1 with the question list", ha="center", va="center", fontsize=7.5, weight="bold", color=INK)
arr((74, 17.6), (74, 15.4))
a.add_patch(FancyBboxPatch((51, 1.2), 46, 14, boxstyle="round,pad=0,rounding_size=1.1", ec=GR, fc="white", lw=.8))
a.text(74, 13, "Question list: the 8 entities queried as hosts", ha="center", va="center", fontsize=7, style="italic", color=MUT)
for x, y, t in ((58, 9.6, "Iran"), (70, 9.6, "Mauritania"), (82, 9.6, "Mexico"), (91.5, 9.6, "NATO"), (76.5, 6.4, "Sudan"), (88.5, 6.4, "Tajikistan"), (74, 3.2, "Reuven Rivlin")): a.text(x, y, t, ha="center", va="center", fontsize=7.2, color=INK)
a.add_patch(FancyBboxPatch((55, 4.9), 13.5, 3.2, boxstyle="round,pad=0,rounding_size=.9", ec=ORG, fc="#fdeee7", lw=.9)); a.text(61.75, 6.4, "Portugal", ha="center", va="center", fontsize=7.4, weight="bold", color=INK)
b = fig.add_axes([.74, .165, .257, .625])
for i, (n, v, lo, hi, w, l2, h2) in enumerate(B):
    y = -i
    b.barh(y + .19, v, .34, color=BLUE); b.barh(y - .19, w, .34, color=GR)
    b.plot([f(lo), f(hi)], [y + .19] * 2, color=INK, lw=.8); b.plot([f(l2), f(h2)], [y - .19] * 2, color=INK, lw=.8)
    b.text(f(hi) + .6, y + .19, f"{v:.1f}", va="center", fontsize=7, color=INK); b.text(max(f(h2), 0) + .6, y - .21, f"{w:.1f}".replace("-", "\u2212"), va="center", fontsize=7, color=INK)
b.axvline(0, color=INK, lw=.6); b.set_yticks([-i for i in range(5)], [x[0] for x in B], fontsize=7.4); b.set_xlim(-1.5, 31); b.set_ylim(-4.5, .5)
b.set_xticks([0, 10, 20, 30]); b.tick_params(length=2, width=.5, labelsize=7.2); b.set_xlabel("MRR reduction without the question list", fontsize=7.6, labelpad=1.5)
for s in ("top", "right", "left"): b.spines[s].set_visible(False)
b.spines["bottom"].set_linewidth(.5); b.tick_params(axis="y", length=0)
fig.text(.605, .945, "(b) MRR reduction by question group", fontsize=8.2, weight="bold", color=INK, va="center")
for x, c, t in ((.605, BLUE, "reverse fact queried on the same day"), (.86, GR, "remaining questions")):
    fig.patches.append(plt.Rectangle((x, .828), .011, .034, transform=fig.transFigure, fc=c, ec="none")); fig.text(x + .016, .843, t, fontsize=7.3, va="center", color=INK)
fig.savefig("fig_leak.pdf"); fig.savefig("fig_leak.png", dpi=200)
