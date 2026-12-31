"""Draw faster-over-time.png from faster-all-models.csv: python3 progress/plot_over_time.py (needs matplotlib).
One panel per model, a point per timed commit of `faster` at the time of that commit. Add each new commit to faster-commits.csv."""
import csv, os
from timing_flags import scored_level
from datetime import datetime, timedelta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as md
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
INK, SOFT, GRID = "#10263f", "#4a5b70", "#e3e9ef"
HUE = {"16-bit": "#007085", "8-bit": "#b3224f"}
read = lambda f: list(csv.DictReader(open(os.path.join(HERE, f))))
when = {r["commit"]: datetime.strptime(r["commit_time_utc"], "%Y-%m-%dT%H:%M:%SZ") for r in read("faster-commits.csv")}
series, paper = {}, {}
for r in read("faster-all-models.csv"):
    if scored_level(r["setting"]) is None or r["attention"] == "sparse": continue
    k = (r["model"], r["precision"])
    series.setdefault(k, []).append((when[r["commit"]], float(r["speedup"]), r["accuracy"] == "pass", r["commit"]))
    if r["paper"]: paper[k] = float(r["paper"])
for v in series.values(): v.sort()
models = sorted({m for m, _ in series}, key=lambda m: -series[(m, "8-bit")][-1][1])
t0, t1 = min(v[0][0] for v in series.values()), max(v[-1][0] for v in series.values())
newest = max(v[-1] for v in series.values())[3]
span = t1 - t0

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
rows = -(-len(models) // 5)
fig, axes = plt.subplots(rows, 5, figsize=(16, 4.55 * rows + 1.2), sharex=True, sharey=True, dpi=170)
fig.subplots_adjust(left=0.045, right=0.985, top=0.835, bottom=0.125, wspace=0.10, hspace=0.24)
top = max(max(paper.values()), max(v[-1][1] for v in series.values())) + 0.25
for ax, m in zip(axes.flat, models):
    for p, c in HUE.items():
        s = series[(m, p)]; x, y = [q[0] for q in s], [q[1] for q in s]
        if (m, p) in paper: ax.axhline(paper[(m, p)], color=c, lw=1.4, ls=(0, (4, 3)), alpha=0.75, zorder=2)
        ax.plot(x, y, color=c, lw=2, zorder=3)
        for q in s: ax.plot(q[0], q[1], "o", ms=7.5, mfc=c if q[2] else "white", mec=c, mew=1.8, zorder=4)
        ax.text(x[-1] + span * 0.05, y[-1], f"{y[-1]:.2f}×", va="center", ha="left", fontsize=11.5, fontweight="bold", color=INK, zorder=5,
                bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_title(m, loc="left", fontsize=13, fontweight="bold", color=INK, pad=8)
    ax.set_xlim(t0 - span * 0.06, t1 + span * 0.34); ax.set_ylim(1, top)
    ax.set_yticks(range(1, int(top) + 1)); ax.set_yticklabels([f"{k}×" for k in range(1, int(top) + 1)], fontsize=11, color=SOFT)
    ax.xaxis.set_major_locator(md.AutoDateLocator(minticks=2, maxticks=4)); ax.xaxis.set_major_formatter(md.DateFormatter("%-d %b"))
    ax.tick_params(axis="x", labelsize=10.5, colors=SOFT, length=3); ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color=GRID, lw=1, zorder=0); ax.set_axisbelow(True)
    for k, sp in ax.spines.items(): sp.set_visible(k == "bottom"); sp.set_color("#b7c3cf")
for ax in list(axes.flat)[len(models):]: ax.set_visible(False)
fig.text(0.045, 0.953, "Speedup over time on every model: the faster branch", fontsize=21, fontweight="bold", va="center")
fig.text(0.045, 0.912, "One warm prediction on H100 SXM, dense attention. 1× is December 8 stock (28175e1d). Each point is a commit we timed, the geometric mean over lengths.",
         fontsize=12, color=SOFT, va="center")
fig.text(0.985, 0.953, f"{t1:%-d %b %Y}", fontsize=12, color=SOFT, ha="right", va="center")
fig.text(0.985, 0.912, "faster " + newest, fontsize=12, color=SOFT, ha="right", va="center")
L = lambda **k: Line2D([], [], **k)
fig.legend(handles=[L(color=HUE["8-bit"], lw=2, marker="o", ms=7.5, label="8-bit"), L(color=HUE["16-bit"], lw=2, marker="o", ms=7.5, label="16-bit"),
                    L(color=SOFT, lw=1.4, ls=(0, (4, 3)), label="Paper, Table S4, same color"),
                    L(color="none", marker="o", ms=7.5, mfc="white", mec=SOFT, mew=1.8, label="Accuracy limit not met, or not tested yet")],
           loc="lower center", bbox_to_anchor=(0.5, 0.044), ncol=4, frameon=False, fontsize=11.5, columnspacing=2, labelcolor=INK)
fig.text(0.5, 0.026, "Commit time in UTC. 200–1,400 tokens (ESMFold2 models to 1,000). The fastest setting measured at each commit, so settings can change along a line.\n"
         "Where there is one dashed line, the paper has the same figure for both precisions. It gives none for Protenix-2.", fontsize=10.5, color=SOFT, ha="center", va="center", linespacing=1.5)
fig.savefig(os.path.join(HERE, "faster-over-time.png"))
