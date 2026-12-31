"""Timings of `faster` on every card we measured: gpu-timings.csv -> gpu-timings.png and the table in progress/README.md.

  python3 progress/plot_gpu_timings.py                      redraw from gpu-timings.csv (needs matplotlib)
  python3 progress/plot_gpu_timings.py --from runs.jsonl    rebuild gpu-timings.csv from a benchmark log first

A row is one warm prediction: a card, a model, a length and a setting, beside December 8 stock with its default settings on the same
card, by the same person and at the same recycles, steps and samples. The newest row of each that has such a partner is kept."""
import csv, io, json, math, os, re, shutil, sys, tempfile
from pathlib import Path
from timing_flags import DENSE_BUILD, attention, precision_flag, scored_level

HERE = os.path.dirname(os.path.abspath(__file__)); at = lambda f: os.path.join(HERE, f)
CARDS = [("NVIDIA H100 80GB HBM3", "H100 SXM"), ("NVIDIA H200", "H200"), ("NVIDIA B200", "B200"), ("NVIDIA A100-SXM4-40GB", "A100"),
         ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "RTX PRO 6000"), ("NVIDIA GeForce RTX 5090", "RTX 5090"), ("NVIDIA L40S", "L40S"), ("NVIDIA L40", "L40"), ("NVIDIA L4", "L4"),
         ("NVIDIA GeForce RTX 4090", "RTX 4090"), ("NVIDIA GeForce RTX 4070 Ti", "RTX 4070 Ti"), ("NVIDIA GeForce RTX 3090", "RTX 3090"), ("NVIDIA A30", "A30"), ("NVIDIA RTX 4500 Ada Generation", "RTX 4500 Ada"), ("NVIDIA RTX 5000 Ada Generation", "RTX 5000 Ada"), ("NVIDIA RTX 2000 Ada Generation", "RTX 2000 Ada"), ("NVIDIA RTX A5000", "RTX A5000"), ("NVIDIA RTX A4000", "RTX A4000"), ("NVIDIA A40", "A40"), ("NVIDIA A10G", "A10G"), ("Tesla T4", "T4")]
MODELS = {"openbind0": "OpenBind-0", "boltz2": "Boltz-2", "rosettafold3": "RosettaFold3", "chai1": "Chai-1", "protenix2": "Protenix-2",
          "opendde": "OpenDDE", "mol1": "Mol-1"}
LENGTHS, STOCK = (400, 1000), "28175e1d"
# pairs that stock refuses at 1,000 tokens for lack of memory, so there is nothing to divide by
NO_STOCK = {("RTX 4070 Ti", m): "stock can't fit it" for m in ("Boltz-2", "OpenDDE")} | {(c, m): "stock can't fit it" for c, m in (("RTX A4000", "Boltz-2"), ("RTX A4000", "Mol-1"), ("RTX 2000 Ada", "Boltz-2"))}

# The table of seconds stands in this folder's README, beside the data.
readme = Path(__file__).resolve().parent / "README.md"
start = "<!-- gpu-timings:start -->"
end = "<!-- gpu-timings:end -->"

def with_table(text, block):
    if text.count(start) != 1 or text.count(end) != 1 or text.index(start) >= text.index(end):
        raise SystemExit(f"Expected one ordered pair of GPU timing markers in {readme}")
    return text.partition(start)[0] + start + "\n" + block + "\n" + end + text.partition(end)[2]

# Check the destination before replacing the CSV or PNG.
with_table(readme.read_text(encoding="utf-8"), "")

pending_csv = None
if "--from" in sys.argv:
    card, new, base, rows = dict(CARDS), {}, {}, []
    same = lambda r: (r["who"], r["recycles"], r["steps"], r["samples"])
    stamp = lambda r: r["ts"].removesuffix("Z")  # Sort :03 before :03.5, as in build_site.py.
    for l in open(sys.argv[sys.argv.index("--from") + 1]):
        r = json.loads(l)
        if r["gpu"] not in card or r["model"] not in MODELS or r["tokens"] not in LENGTHS or not r["warm"] or not set((r.get("defines") or "").split()) <= DENSE_BUILD: continue
        k = (r["gpu"], r["model"], r["tokens"], same(r))
        if r["commit"].startswith(STOCK):
            if not r["flags"] and (k not in base or stamp(r) >= stamp(base[k])): base[k] = r
            continue
        level = scored_level(r["flags"])
        if level is None: continue
        flag = precision_flag(r["flags"])
        if flag is None and not re.search("H[12]00|A100|A30|A10G|A40|T4", r["gpu"]): continue
        if attention(r["gpu"], r["model"], r["tokens"], "8-bit" if flag == "--fp8" else "16-bit", r["flags"], r["commit"], r["ts"], r.get("defines")) == "sparse": continue
        rows.append((k, k[:3] + ("8-bit" if flag == "--fp8" else "16-bit", level), r))
    for b, k, r in rows:
        if b in base and (k not in new or stamp(r) >= stamp(new[k])): new[k] = r
    if not new: raise SystemExit("No paired timings to plot")
    # Keep the existing CSV until all rows, the chart and the table are ready.
    with io.StringIO(newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow("card,model,tokens,precision,setting,seconds,stock_seconds,speedup,measured,commit".split(","))
        for k in sorted(new, key=lambda k: ([c for c, _ in CARDS].index(k[0]), list(MODELS).index(k[1]), k[2:])):
            r = new[k]; b = base[k[:3] + (same(r),)]
            if not all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in (r.get("total_ms"), b.get("total_ms"))):
                raise SystemExit(f"Expected positive finite times for {card[k[0]]}, {MODELS[k[1]]}, {k[2]} tokens")
            w.writerow([card[k[0]], MODELS[k[1]], k[2], k[3], r["flags"] or "default", f"{r['total_ms'] / 1e3:.2f}", f"{b['total_ms'] / 1e3:.2f}",
                              f"{b['total_ms'] / r['total_ms']:.2f}", r["ts"][:10], r["commit"][:8]])
        pending_csv = f.getvalue()

with io.StringIO(pending_csv) if pending_csv is not None else open(at("gpu-timings.csv")) as f:
    rows = [r for r in csv.DictReader(f) if scored_level(r["setting"]) is not None]
cards = [c for _, c in CARDS if any(r["card"] == c for r in rows)]
def best(c, m, n, p=None):       # the fastest measured setting
    s = [r for r in rows if (r["card"], r["model"], r["tokens"]) == (c, m, str(n)) and p in (None, r["precision"])]
    return min(s, key=lambda r: float(r["seconds"])) if s else None
def mean(c, m, p):               # over the lengths, None until both are measured
    s = [best(c, m, n, p) for n in LENGTHS]
    return math.exp(sum(math.log(float(r["speedup"])) for r in s) / len(s)) if all(s) else None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
INK, SOFT, GRID, HUE = "#10263f", "#4a5b70", "#e3e9ef", {"16-bit": "#007085", "8-bit": "#b3224f"}
names = list(MODELS.values())[::-1]
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
drawn = [c for c in cards if sum(best(c, m, LENGTHS[-1]) is not None for m in names) > 2]   # (a card with one or two models timed is in the table only)
if not drawn: raise SystemExit("No card has three models timed at 1,000 tokens")
top = max((v for c in drawn for m in names for p in HUE if (v := mean(c, m, p))), default=None)
if top is None: raise SystemExit("No chart series has timings at both lengths")
wide = min(len(drawn), 4); high = math.ceil(len(drawn) / wide)
fig, axes = plt.subplots(high, wide, figsize=(13, 1.7 + 4.6 * high), sharey=True, sharex=True, dpi=200, squeeze=False)
H = 1.7 + 4.6 * high
fig.subplots_adjust(left=0.115, right=0.985, top=1 - 1.45 / H, bottom=1.1 / H, wspace=0.08, hspace=0.2)
for ax in axes.flat[len(drawn):]: ax.set_visible(False)
for ax, c in zip(axes.flat, drawn):
    for y, m in enumerate(names):
        for p, dy in (("16-bit", 0.2), ("8-bit", -0.2)):
            v = mean(c, m, p)
            if v: ax.barh(y + dy, v, height=0.34, color=HUE[p], zorder=2)
            ax.text((v or 1) + 0.05, y + dy, f"{v:.2f}×" if v else NO_STOCK.get((c, m), "not timed yet"), va="center", fontsize=10, color=INK if v else SOFT, zorder=4)
    ax.set_title(c, loc="left", fontsize=14, fontweight="bold", color=INK, pad=8)
    ax.set_xlim(0, top + 0.55); ax.set_ylim(-0.55, len(names) - 0.45)
    ax.set_xticks(range(int(top) + 1)); ax.set_xticklabels([f"{k}×" for k in range(int(top) + 1)], fontsize=10.5, color=SOFT)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=12, color=INK)
    ax.grid(axis="x", color=GRID, lw=1, zorder=0); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.axvline(1, color="#8796a6", lw=1.2, zorder=3)
fig.text(0.015, 1 - 0.40 / H, "Speedup of the faster branch by card", fontsize=20, fontweight="bold", va="center")
fig.text(0.015, 1 - 0.78 / H, "One warm prediction, geometric mean of 400 and 1,000 tokens. 1× is December 8 stock (28175e1d), default settings, same card.", fontsize=11.5, color=SOFT, va="center")
fig.text(0.985, 1 - 0.40 / H, max(r["measured"] for r in rows), fontsize=12, color=SOFT, ha="right", va="center")
fig.legend(handles=[Patch(color=h, label=p) for p, h in HUE.items()], loc="lower center", bbox_to_anchor=(0.5, 0.3 / H), ncol=2, frameon=False, fontsize=11.5, labelcolor=INK)
fig.text(0.5, 0.16 / H, "Stock already used 8-bit in part of the trunk on the RTX and L40S cards, so their 16-bit bars compare 16-bit with 8-bit.", fontsize=10.5, color=SOFT, ha="center", va="center")
png = io.BytesIO()
fig.savefig(png, format="png", facecolor="white")

n = LENGTHS[-1]
cell = lambda r: f"{float(r['stock_seconds']):.1f} → **{float(r['seconds']):.1f}** ({float(r['speedup']):.2f}×)" if r else "–"
table = [f"| Model, {n:,} tokens | " + " | ".join(cards) + " |", "|---|" + "---:|" * len(cards)]
table += [f"| {m} | " + " | ".join(cell(best(c, m, n)) for c in cards) + " |" for m in names[::-1]]
commits = "; ".join(f"{c}: " + ", ".join(f"`{x}`" for x in sorted({r["commit"] for r in rows if r["card"] == c})) for c in cards)
block = "\n".join(table) + f"\n\nMeasured up to {max(r['measured'] for r in rows)}. Commits: {commits}."
# Stage all writes first. Replacement is atomic for each file separately.
with tempfile.TemporaryDirectory(dir=readme.parent) as tmp:
    outputs = {}
    def stage(name):
        path = Path(tmp) / name
        outputs[path] = readme.with_name(name)
        return path

    if pending_csv is not None:
        stage("gpu-timings.csv").write_bytes(pending_csv.encode("utf-8"))
    stage("gpu-timings.png").write_bytes(png.getvalue())

    # Retain unrelated edits made while the chart was rendering.
    current = readme.read_text(encoding="utf-8")
    updated = with_table(current, block)
    if current != updated:
        stage(readme.name).write_text(updated, encoding="utf-8")
    for path, target in outputs.items():
        if target.exists(): shutil.copymode(target, path)
    if readme.read_text(encoding="utf-8") != current:
        raise SystemExit(f"{readme} changed while staging the table. Please rerun.")
    for path, target in outputs.items():
        path.replace(target)
print(block)
