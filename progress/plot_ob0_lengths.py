"""Plot the most recent OpenBind-0 sweep with all three settings in both precisions."""
import math
from pathlib import Path
from statistics import geometric_mean

HERE = Path(__file__).resolve().parent
if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(HERE.parent))

from benchmarks.audit_ob0_attention import audit
from progress.warp_diffusion_toma import FILE, LENGTHS, cell, diffusion_toma, ms, read

COLORS = {"8": ("#c41051", "#DC759A", "#F5B3C9"), "16": ("#006b91", "#4AA4BE", "#98D4E2")}
SETTINGS = ("Dense", "Sparse", "ToMA only")


def latest(points):
    """A point in only one precision must never advance the other panel."""
    by_run = {}
    for point in points:
        run = (point["time"], point["commit"], point["name"])
        by_run.setdefault(run, set()).add(point["precision"])
    complete = [run for run, modes in by_run.items() if modes == {"8-bit", "16-bit"}]
    if not complete:
        raise ValueError("No paired diffusion ToMA sweep in both precisions")
    return max(complete)[2]


def measurements(root):
    bench = root / "benchmarks"
    controls = {(r["commit"], r["precision_bits"]): r for r in read(root / "progress/ob0-attention.csv")}
    points = diffusion_toma(bench, controls)
    label = latest(points)
    audit(root, through=label)
    summaries = [controls[label, bits] for bits in COLORS]
    if len({(r["sha"], r["binary_sha256"], r["commit_time_utc"]) for r in summaries}) != 1:
        raise ValueError(f"Different builds for the two precisions at {label}")
    merged = {cell(r): r for r in read(bench / FILE) if r["commit"] == label}
    paired = {cell(r): r for r in read(bench / "ob0-attention-timings.csv") if r["commit"] == label}

    data = {}
    for bits in COLORS:
        columns = [[], [], []]
        for size in LENGTHS:
            key = label, bits, size
            r, m = paired[key], merged[key]
            stock = ms(r, "stock_ms")
            if stock != ms(m, "stock_ms"):
                raise ValueError(f"Stock mismatch at {key}")
            for series, duration in zip(columns, (ms(r, "dense_ms"), ms(r, "sparse_ms"), ms(m, "warm_ms"))):
                series.append(stock / duration)
        for series, field in zip(columns, ("dense_geomean", "sparse_geomean")):
            expected = float(controls[label, bits][field])
            if not math.isclose(geometric_mean(series), expected, rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Mismatched {field} for {label} {bits}-bit")
        data[bits] = columns
    return label, data


def plot(label, data, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink, soft = "#122338", "#4c617a"
    x = [int(size) for size in LENGTHS]
    fig = plt.figure(figsize=(12.4, 5.8), facecolor="white", dpi=190)

    def text(left, y, value, size, color=soft, weight="normal", align="left"):
        fig.text(left, y, value, va="center", ha=align, fontsize=size, color=color, weight=weight)

    text(.046, .936, "OpenBind-0 speedup by length", 19, ink, "bold")
    text(.964, .938, "H100 SXM  ·  " + label, 11, align="right")
    text(.046, .862, "Warm runtime relative to 28175e1. Each legend value is the geometric mean over seven lengths.", 11)
    for panel, (bits, colors) in enumerate(COLORS.items()):
        dx = .49 * panel
        ax = fig.add_axes([.089 + dx, .205, .374, .461])
        text(.046 + dx, .766, bits + "-bit", 14, colors[0], "bold")
        for i, (name, color, y) in enumerate(zip(SETTINGS, colors, data[bits])):
            # Keep the dense reference visible at crossings and shared points.
            ax.plot(x, y, lw=2.2, color=color, zorder=4-i, solid_capstyle="round")
            left = .046 + dx + .136 * i
            fig.add_artist(Line2D([left, left + .02], [.71, .71], color=color, lw=2.4,
                                  transform=fig.transFigure))
            text(left + .0255, .71, f"{name} {geometric_mean(y):.3f}×", 9.85, ink, "bold")
        ax.margins(x=.016, y=.08)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bfcedb")
        ax.set_xticks(x, [f"{n:,}" for n in x])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 3, 4, 5, 10]))
        ax.yaxis.set_major_formatter("{x:g}×")
        ax.tick_params(length=0, pad=7, colors=soft, labelsize=9.4)
        ax.grid(axis="y", color="#e9eff4", lw=.73)
        ax.set_xlabel("Tokens", labelpad=7, color=soft, fontsize=10)
    fig.add_artist(Line2D([.046, .964], [.093, .093], color="#dce5ec", lw=.9, transform=fig.transFigure))
    text(.046, .047, "The lightest lines show early diffusion token merging with dense attention. Atoms stay separate.", 10)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    label, data = measurements(HERE.parent)
    plot(label, data, HERE / "ob0-diffusion-toma-length.png")
    print(f"Drew {label} from paired measurements at {len(LENGTHS)} lengths.")
