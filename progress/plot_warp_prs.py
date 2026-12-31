"""Render the paired timing checks for changes that landed on warp-hopper."""
import csv
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def read_trials(path):
    groups = defaultdict(list)
    seen = set()
    with path.open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            bits = r["precision_bits"]
            if bits not in ("8", "16"):
                raise ValueError(f"Unknown precision {bits}")
            key = r["change"], r["baseline"], r["calls"], int(r["count_per_arm"]), bits
            test = key, r["recipe"], int(r["tokens"])
            before, after = Decimal(r["before_ms"]), Decimal(r["after_ms"])
            if test in seen or min(before, after) <= 0 or key[3] < 1:
                raise ValueError(f"Invalid or repeated trial {test}")
            if key[2] not in ("warm", "first") or test[1] not in ("dense", "spatt", "toma"):
                raise ValueError(f"Unknown protocol {test}")
            if r["status"] not in ("active", "control"):
                raise ValueError(f"Unknown status {test}")
            seen.add(test)
            if r["status"] == "active":
                groups[key].append((test[1], test[2], before - after, float((before - after) / before) * 100))
    if not groups:
        raise ValueError("No active timings")
    return groups


def draw(groups, output):
    ink, gray, green, blue = "#14263B", "#51677C", "#007A67", "#46698A"
    max_gain = max(abs(r[3]) for rows in groups.values() for r in rows)
    limit = max(0.25, math.ceil(4 * max_gain) / 4)
    width = 1060
    height = 136 + sum(75 + 37 * len(v) for v in groups.values())
    fig = Figure(figsize=(width / 100, height / 100), dpi=100, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def text(x, y, label, size=13, color=ink, weight="normal", align="left"):
        ax.text(x, y, label, fontsize=size, color=color, fontweight=weight, va="center",
                ha=align, fontfamily="DejaVu Sans")

    text(38, 42, "OpenBind-0  ·  time saved per prediction", 22, weight="bold")
    text(39, 81, "H100 SXM     /     approximation level 2     /     median per setting", 13, gray)
    y = 108
    for (change, baseline, calls, count, bits), rows in groups.items():
        color = green if calls == "warm" else blue
        ax.plot([39, width - 39], [y, y], lw=0.85, color="#D9E1E9")
        text(39, y + 32, f"{change}  vs  {baseline}     ·     {bits}-bit", 15, ink, "bold")
        protocol = "warm runs" if calls == "warm" else "first calls"
        text(1020, y + 32, f"{count} {protocol} per setting", 12.5, gray, align="right")
        y += 66
        for mode, tokens, ms, gain in rows:
            text(39, y, f"{tokens:,} tokens", 13)
            text(185, y, mode if mode == "dense" else "--" + mode, 12.5, gray)
            span = 420 * abs(gain) / limit
            tint = color if ms >= 0 else "#A3462D"
            ax.add_patch(Rectangle((318, y - 7), span, 14, facecolor=tint, linewidth=0))
            text(857, y, f"{gain:.2f}%", 13, tint, "bold", "right")
            text(1020, y, f"{ms:.2f} ms", 13, ink, align="right")
            y += 37
        y += 9
    text(39, y - 2, "Each row compares two settings in one build. The seven-length scores are tracked separately.", 11.6, gray)
    fig.savefig(output, dpi=180)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    data = folder.parent / "benchmarks" / "ob0-pr-timings.csv"
    draw(read_trials(data), folder / "warp-pr-wins.png")
