"""Main figures for the question-list finding.
fig_leak.pdf  : left, one real mirrored test event; right, loss when the list is removed, by question type (95% day bootstrap).
fig_order.pdf : test MRR with and without the list against the reruns of history-only models."""
import sys, json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT = sys.argv[1]; L = "work/lcl/"; B = "work/nng/work/data/raw/data/"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
INK, MUT, BLUE, ORG, GRID = "#1a1a19", "#5f5e5a", "#2a78d6", "#c8501e", "#e4e3df"
P = [("LogCL", "ICEWS14", "live/logcl_question_list_seed0__arrays__logcl_%s_seed0.npz"), ("Re-Temp", "ICEWS14", "liveL/listmodels__arrays__retemp_orig_%s_seed0.npz"),
     ("LogCL", "ICEWS18", "liveN/listmodels3__arrays__logcl_i18_%s_seed0.npz"), ("Re-Temp", "ICEWS18", "liveM/listmodels2__arrays__retemp_i18_%s_seed0.npz"),
     ("Re-Temp", "ICEWS05-15", "liveM/listmodels2__arrays__retemp_i0515_%s_seed0.npz")]
def ci(t, e, m):
    t = np.unique(t, return_inverse=True)[1]; n = t.max() + 1; s, c = np.bincount(t[m], e[m], n), np.bincount(t[m], minlength=n)
    I = np.random.default_rng(0).integers(0, n, (5000, n)); return (e[m].mean(), *np.percentile(s[I].sum(1) / c[I].sum(1), [2.5, 97.5]))
rows = []
for m, ds, f in P:
    a, b = np.load(L + f % "released"), np.load(L + f % "strict"); q = a["test_question"].astype(int); assert (q == b["test_question"]).all()
    x, y = 100 / a["test_rank"].astype(float), 100 / b["test_rank"].astype(float); e = x - y
    nr = len(open(B + ds.replace("ICEWS14", "ICEWS14s") + "/relation2id.txt").read().strip().split("\n"))
    H = {(s, o, d, r >= nr) for s, r, o, d in q.tolist()}; g = np.array([(o, s, d, r >= nr) in H for s, r, o, d in q.tolist()])
    rows.append(dict(model=m, data=ds, share=100 * g.mean(), rev=ci(q[:, 3], e, g), oth=ci(q[:, 3], e, ~g), list=x.mean(), nolist=y.mean()))
json.dump(rows, open(OUT + "/fig_qlist_numbers.json", "w"), indent=1)
for r in rows: print(r["model"], r["data"], *("%.2f [%.2f, %.2f]" % r[k] for k in ("rev", "oth")), "%.1f%%" % r["share"], "%.2f %.2f" % (r["list"], r["nolist"]))
# ---- figure 1
fig = plt.figure(figsize=(6.75, 2.2)); ax = fig.add_axes([.005, .02, .53, .96]); ax.axis("off"); ax.set(xlim=(0, 100), ylim=(0, 56))
def box(x, y, w, h, fc="white", ec=MUT, lw=.7): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
def arrow(a, b, c=MUT, lw=.8, rad=0, ls="-"): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, color=c, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
T = lambda x, y, s, **k: ax.text(x, y, s, **{**dict(va="center", ha="center", color=INK, fontsize=7), **k})
T(1, 53.5, "(a) One event, two rows, two questions", ha="left", fontsize=8, weight="bold")
box(24, 43, 52, 6.4, "#f4f3ef"); T(50, 46.2, "3 Dec 2014: João Lourenço visits Portugal")
for x, s, r, o, k in ((1, "João Lourenço", "Make a visit", "Portugal", 0), (52, "Portugal", "Host a visit", "João Lourenço", 1)):
    box(x, 30.5, 47, 6.4); T(x + 23.5, 33.7, f"{s},  {r},  {o}"); arrow((40 if k == 0 else 60, 43), (x + 23.5, 37.1))
    box(x, 16.5, 47, 6.4, "#eaf2fc", BLUE); T(x + 23.5, 19.7, f"{s},  {r},  ?"); arrow((x + 23.5, 30.5), (x + 23.5, 23.1))
T(50, 40.2, "stored as two rows", color=MUT, fontsize=6.8, style="italic"); T(50, 26.9, "asked as two questions, in one list", color=MUT, fontsize=6.8, style="italic")
arrow((62, 16.3), (30, 9.9), ORG, 1.2); box(1, 3.2, 47, 6.4, "#fdf0ea", ORG); T(24.5, 6.4, "Answer to the left question: Portugal")
T(75.5, 9.2, "The right question names Portugal\nas a host that day.", color=INK, fontsize=7.2, linespacing=1.15)
ax = fig.add_axes([.71, .185, .28, .665]); h = .36; Y = np.arange(5)[::-1]
for k, c, d in (("rev", BLUE, .2), ("oth", "#a5a49d", -.2)):
    v = np.array([r[k] for r in rows]); ax.barh(Y + d, v[:, 0], h, color=c, lw=0); ax.errorbar(v[:, 0], Y + d, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, elinewidth=.7, capsize=1.5, capthick=.7)
    for y, z in zip(Y + d, v): ax.text(max(z[2], 0) + .6, y, f"{z[0]:.1f}".replace("-", "−"), va="center", fontsize=6.8, color=INK)
ax.set(yticks=Y, yticklabels=[f"{r['model']}, {r['data']}" for r in rows], xlim=(-1.5, 31), xticks=[0, 10, 20, 30], ylim=(-.55, 4.55)); ax.axvline(0, color=INK, lw=.6)
ax.set_xlabel("MRR lost without the list", fontsize=7.5, labelpad=2); ax.tick_params(length=2, width=.6, labelsize=7.2); ax.tick_params(axis="y", length=0); ax.spines[["top", "right", "left"]].set_visible(False); ax.xaxis.grid(True, color=GRID, lw=.5); ax.set_axisbelow(True)
fig.text(.56, .953, "(b) Who loses when the list is removed", fontsize=8, weight="bold", va="center", color=INK)
for x, c, s in ((.56, BLUE, "reverse fact asked that day"), (.80, "#a5a49d", "all other questions")): fig.patches.append(plt.Rectangle((x, .872), .012, .03, transform=fig.transFigure, fc=c, lw=0)); fig.text(x + .017, .887, s, fontsize=7, va="center", color=INK)
fig.savefig(OUT + "/fig_leak.pdf"); fig.savefig(OUT + "/fig_leak.png", dpi=250); plt.close(fig)
# ---- figure 2
HIST = {"ICEWS14": {"CognTKE": 45.85, "FreqDiff": 44.00, "NADEx": 38.39}, "ICEWS18": {"FreqDiff": 33.00, "NADEx": 28.21}, "ICEWS05-15": {"CognTKE": 50.91, "FreqDiff": 48.28, "NADEx": 41.16}}
C = {"LogCL": BLUE, "Re-Temp": ORG}; MK = {"LogCL": "o", "Re-Temp": "s"}
fig, A = plt.subplots(1, 3, figsize=(6.75, 1.95)); fig.subplots_adjust(.05, .12, .875, .80, wspace=.78)
for ax, ds in zip(A, HIST):
    R = [r for r in rows if r["data"] == ds]; v = [r[k] for r in R for k in ("list", "nolist")] + list(HIST[ds].values()); pad = .09 * (max(v) - min(v))
    for n, z in HIST[ds].items(): ax.plot([0, 1], [z, z], color="#8b8a84", lw=1.1, ls=(0, (4, 2))); ax.text(1.06, z, f"{n} {z:.2f}", fontsize=6.8, va="center", color=MUT)
    ends = sorted(R, key=lambda r: r["nolist"]); lab = [r["nolist"] for r in ends]; gap = .085 * (max(v) - min(v))
    if len(lab) == 2 and lab[1] - lab[0] < 2 * gap * .6: c = sum(lab) / 2; lab = [c - gap * .6, c + gap * .6]
    if ds == "ICEWS14": lab = [39.35, 40.35]
    for r, y in zip(ends, lab): ax.text(1.06, y, f"{r['model']} {r['nolist']:.2f}", fontsize=6.8, va="center", color=INK)
    le = sorted(R, key=lambda r: r["list"]); ll = [r["list"] for r in le]
    if len(ll) == 2 and ll[1] - ll[0] < 2 * gap * .6: c = sum(ll) / 2; ll = [c - gap * .6, c + gap * .6]
    for r, y in zip(le, ll): ax.text(-.06, y, f"{r['list']:.2f}", fontsize=6.8, va="center", ha="right", color=INK)
    for r in R: ax.plot([0, 1], [r["list"], r["nolist"]], color=C[r["model"]], lw=1.8, marker=MK[r["model"]], ms=4.2, mec="white", mew=.6, clip_on=False)
    ax.set(xlim=(0, 1), xticks=[0, 1], xticklabels=["with list", "without"], yticks=[], ylim=(min(v) - pad, max(v) + pad)); ax.set_title(ds, fontsize=8, weight="bold", pad=4); ax.tick_params(length=0, labelsize=7.2); ax.spines[["top", "bottom"]].set_visible(False); ax.spines[["left", "right"]].set_color(GRID)
hd = [plt.Line2D([], [], color=C[k], lw=1.8, marker=MK[k], ms=4.2, mec="white", mew=.6, label=f"{k} (reads the list)") for k in C] + [plt.Line2D([], [], color="#8b8a84", lw=1.1, ls=(0, (4, 2)), label="history-only model, rerun")]
fig.legend(handles=hd, loc="upper center", ncol=3, fontsize=7.2, frameon=False, bbox_to_anchor=(.48, 1.02), handlelength=2.2, columnspacing=2)
fig.savefig(OUT + "/fig_order.pdf"); fig.savefig(OUT + "/fig_order.png", dpi=250)
