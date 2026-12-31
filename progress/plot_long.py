"""Draw long-inputs.png from long-inputs.csv: python3 progress/plot_long.py (needs matplotlib).
Seconds per prediction at 2,000 tokens and more, with the speedup over stock beside each bar. The newest row of each
model, length and mode is drawn. A row without seconds and with a note (such as "out of memory") prints the note."""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
INK, SOFT, GRID = "#10263f", "#4a5b70", "#e3e9ef"
MODES = [("stock", "#9aa7b4", "December 8 stock (28175e1d)"), ("16-bit", "#007085", "faster, 16-bit"), ("8-bit", "#b3224f", "faster, 8-bit")]
last = {}
for r in csv.DictReader(open(os.path.join(HERE, "long-inputs.csv"))):
    if r["attention"] == "sparse": continue
    k = (r["model"], int(r["tokens"]), r["mode"])
    if k not in last or r["measured"] >= last[k]["measured"]: last[k] = r
sec = lambda *k: float(last[k]["seconds"]) if k in last and last[k]["seconds"] else None
models = list(dict.fromkeys(k[0] for k in last)); lengths = sorted({k[1] for k in last})
top = max(float(r["seconds"]) for r in last.values() if r["seconds"])
new = max((r for k, r in last.items() if k[2] != "stock"), key=lambda r: r["measured"])
# (the builds shown, newest first: a model is timed again only when a change touches its long inputs)
builds = "faster " + ", ".join(dict.fromkeys(r["commit"] for r in sorted((r for k, r in last.items() if k[2] != "stock" and r["seconds"]), key=lambda r: r["measured"], reverse=True)))

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
n = len(models); W = 6.3 if n < 3 else 4.9; H = 1.75 + 0.36 * 3.7 * len(lengths)
fig, axes = plt.subplots(1, n, figsize=(W * n + 0.6, H), dpi=200, sharey=True, squeeze=False)
fig.subplots_adjust(left=(0.62 + 0.055 * 13.2) / (W * n + 0.6), right=0.985, top=1 - 1.42 / H, bottom=0.62 / H, wspace=0.05)
notes = []
for ax, m in zip(axes[0], models):
    for i, L in enumerate(lengths):
        for j, (mode, hue, _) in enumerate(MODES):
            y = i * 3.7 + j; s = sec(m, L, mode); b = sec(m, L, "stock"); r = last.get((m, L, mode))
            if s is None:
                ax.text(top * 0.012, y, (r or {}).get("note") or "not timed yet", va="center", fontsize=11, color=SOFT); continue
            ax.barh(y, s, height=0.88, color=hue, zorder=2)
            t = f"{s:.0f} s"
            ax.text(s + top * 0.012, y, t, va="center", fontsize=11.5, color=INK)
            if mode != "stock" and b: ax.text(s + top * (0.012 + 0.022 * 6.3 / W * len(t)), y, f"{b / s:.2f}×", va="center", fontsize=11.5, fontweight="bold", color=INK)
            if r["note"]: notes.append(f"{m}, {L:,} tokens, {mode}: {r['note']}.")
    ax.set_title(m, loc="left", fontsize=15, fontweight="bold", pad=8)
    ax.set_xlim(0, top * (1.24 if n < 3 else 1.32)); ax.set_ylim(len(lengths) * 3.7 - 1.05, -0.8)
    ax.set_yticks([i * 3.7 + 1 for i in range(len(lengths))]); ax.set_yticklabels([f"{L:,}\ntokens" for L in lengths], fontsize=12, color=INK)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True)); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f} s")
    ax.tick_params(length=0, labelsize=11); ax.tick_params(axis="x", colors=SOFT)
    ax.grid(axis="x", color=GRID, lw=1, zorder=0); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    ax.axvline(0, color="#b7c3cf", lw=1.2, zorder=3)
fig.text(0.02, 1 - 0.30 / H, "Long inputs: seconds per prediction", fontsize=20, fontweight="bold", va="center")
fig.text(0.02, 1 - 0.66 / H, "One warm prediction on H100 SXM (80 GB), dense attention, 10 recycles, five samples. Bold is the speedup over stock at the same length.", fontsize=11.5, color=SOFT, va="center")
fig.text(0.985, 1 - 0.30 / H, f"{new['measured'][:10]}, {builds}", fontsize=11.5, color=SOFT, ha="right", va="center")
if notes: fig.text(0.985, 1 - 0.92 / H, " ".join(notes), fontsize=11.5, color=SOFT, ha="right", va="center")
fig.legend(handles=[Patch(color=h, label=l) for _, h, l in MODES], loc="lower center", bbox_to_anchor=(0.5, 0.02 / H), ncol=3, frameon=False, fontsize=11.5)
fig.savefig(os.path.join(HERE, "long-inputs.png"), facecolor="white")
