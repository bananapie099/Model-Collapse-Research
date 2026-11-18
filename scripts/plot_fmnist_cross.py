"""Cross-strategy figure for Experiment 7 (SQ3 on images): how much real data each strategy uses against what it keeps.

Usage (from the repository root):
    python3 scripts/plot_fmnist_cross.py

Reads only results/fmnist/summary_all.csv (scripts/combine_fmnist_summary.py) and writes, at 300 dpi,
figures/fmnist/cross/fig_sq3_real_vs_rare.png:
  A  late share of Trouser (share / true weight, mean over generations 11 to 20, median over seeds) against the real
     images used (real_used_total, log scale), one point per condition,
  B  FID at generation 20 (median over seeds) against the same x axis.
Points are coloured and shaped by strategy (colour alone cannot separate eight strategies on a scatter), labelled with
a short name, and open for conditions with 3 seeds instead of 5. The injection points are joined from no prevention
(x = 0) through 5, 10, 25 and 50% to fresh real data (x = 1). Dashed lines: the fresh real data and no prevention
levels. Points whose markers would overlap (same x, close y) are spread sideways; their x value is unchanged.
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results" / "fmnist" / "summary_all.csv"
OUT = ROOT / "figures" / "fmnist" / "cross" / "fig_sq3_real_vs_rare.png"

# strategy in summary_all.csv -> (legend name, colour, marker). Colours: the categorical slots 1-8 of the palette used
# by the other figures (fresh real blue and no prevention orange as there); markers give a second cue.
STRATEGIES = {
    "no prevention": ("no prevention", "#eb6834", "s"),
    "fresh real data": ("fresh real data", "#2a78d6", "D"),
    "real data injection": ("real data injection", "#008300", "o"),
    "provenance filtering": ("provenance filtering", "#1baf7a", "^"),
    "quality filtering": ("quality filtering", "#eda100", "v"),
    "retrieval anchoring": ("retrieval anchoring", "#6250d6", "P"),
    "direct reuse": ("direct reuse", "#e34948", "X"),
    "multi-agent verification": ("multi-agent verification", "#e87ba4", "p"),
}
SHORT = {
    "no_prevention": "no prevention",
    "fresh_real": "fresh real",
    "real_data_injection0.05": "inject 5%",
    "real_data_injection0.1": "inject 10%",
    "real_data_injection0.25": "inject 25%",
    "real_data_injection0.5": "inject 50%",
    "provenance_trained_r0.5": "provenance",
    "quality_conf_keep0.5": "quality",
    "retrieval_uniform_m10000_frac0.25_s0.5": "retrieval",
    "real_reuse_injection0.25": "reuse 25%",
    "verification_fixed_k3_majority_q0.05": "verif. majority",
    "verification_fixed_k3_majority_q0.05_real0.1": "verif. + 10% real",
    "verification_fixed_k3_all_q0.05": "verif. all",
    "verification_fixed_k3_any_q0.05": "verif. any",
}
PANELS = (
    ("A", "late_share_gen11_20", "Trouser late share (share / true weight, generations 11-20)"),
    ("B", "final_fid", "FID at generation 20 (lower is better)"),
)
DODGE = 0.03  # sideways spread between overlapping points, in decades of the log x axis
SAME_X = 0.02  # x values closer than this (decades) count as the same x for overlap
OVERLAP_Y = 0.04  # y values closer than this share of the panel's y range count as overlapping
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
FOOTNOTE = (
    "Real images used counts draws, including repeats from the fresh pool, plus the 10,000 images of generation 0. "
    "Real images used only by a judge (detector, verifiers, scorer) are not on the x axis.\n"
    "Open markers: 3 seeds (verification all and any); filled: 5 seeds. Points that would overlap are spread "
    "sideways; all of them are at their x value (e.g. 10,000). Medians over seeds, from results/fmnist/summary_all.csv."
)


def load(path=SUMMARY):
    """One point per condition: the Trouser row of summary_all.csv (FID is the same in every class row)."""
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["class"] == "1"]
    points = []
    for r in rows:
        if r["strategy"] not in STRATEGIES:
            raise ValueError(f"unknown strategy {r['strategy']!r} in {path}")
        points.append(
            {
                "condition": r["condition"],
                "strategy": r["strategy"],
                "seeds": int(r["seeds"]),
                "x": float(r["real_used_total"]),
                "late_share_gen11_20": float(r["late_share_gen11_20"]),
                "final_fid": float(r["final_fid"]),
            }
        )
    if len({p["condition"] for p in points}) != len(points):
        raise ValueError("a condition has more than one Trouser row")
    return points


def dodge(points, key, tol):
    """Display x per condition: points with (nearly) the same x and y within tol of a neighbour are spread sideways in
    log x, each around its own x."""
    shown = {p["condition"]: p["x"] for p in points}
    big = []  # clusters of 3 or more points: labelled as one block
    groups, cur = [], []
    for p in sorted(points, key=lambda p: p["x"]):
        if cur and math.log10(p["x"] / cur[-1]["x"]) > SAME_X:
            groups.append(cur)
            cur = []
        cur.append(p)
    groups.append(cur)
    for group in groups:
        group.sort(key=lambda p: (p[key], p["condition"]))
        clusters, cur = [], [group[0]]
        for p in group[1:]:
            if p[key] - cur[-1][key] <= tol:
                cur.append(p)
            else:
                clusters.append(cur)
                cur = [p]
        clusters.append(cur)
        for c in clusters:
            for i, p in enumerate(c):
                shown[p["condition"]] = p["x"] * 10 ** (DODGE * (i - (len(c) - 1) / 2))
            if len(c) >= 3:
                big.append(c)
    return shown, big


def label_offset(panel, p, shown, points, key):
    """Text offset (points) and alignment for a point label: rotated above a sideways-spread cluster, else beside."""
    override = LABELS.get((panel, p["condition"]))
    if override:
        return override
    if shown[p["condition"]] != p["x"]:
        return (0, 7), dict(rotation=90, ha="center", va="bottom")
    return (6, 0), dict(ha="left", va="center")


# hand placement where the default (right of the point) would collide; offsets in points
LABELS = {
    ("A", "fresh_real"): ((0, -9), dict(ha="center", va="top")),
    ("A", "provenance_trained_r0.5"): ((-6, 0), dict(ha="right", va="center")),
    ("A", "real_data_injection0.5"): ((0, 8), dict(ha="center", va="bottom")),
    ("A", "real_data_injection0.05"): ((5, -5), dict(ha="left", va="top")),
    ("A", "verification_fixed_k3_majority_q0.05_real0.1"): ((-3, 7), dict(ha="right", va="bottom")),
    ("A", "real_data_injection0.1"): ((6, -3), dict(ha="left", va="top")),
    ("B", "fresh_real"): ((5, 6), dict(ha="left", va="bottom")),
    ("B", "provenance_trained_r0.5"): ((5, -5), dict(ha="left", va="top")),
    ("B", "real_data_injection0.05"): ((-6, -5), dict(ha="right", va="top")),
    ("B", "real_data_injection0.1"): ((5, 5), dict(ha="left", va="bottom")),
    ("B", "verification_fixed_k3_majority_q0.05_real0.1"): ((0, -8), dict(ha="center", va="top")),
    ("B", "real_data_injection0.25"): ((0, -9), dict(ha="center", va="top")),
    ("B", "real_data_injection0.5"): ((0, -9), dict(ha="center", va="top")),
}
# reference-line labels: left end where the right end is crowded
REF_LEFT = {("A", "fresh_real"), ("B", "fresh_real")}


def draw(points, out):
    """Draw and save the two-panel figure; returns the points drawn per panel at their CSV values."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharex=True)
    lo, hi = min(p["x"] for p in points), max(p["x"] for p in points)
    by_cond = {p["condition"]: p for p in points}
    inj = sorted((p for p in points if p["strategy"] == "real data injection"), key=lambda p: p["x"])
    chain = (
        [by_cond[c] for c in ("no_prevention",) if c in by_cond]
        + inj
        + [by_cond[c] for c in ("fresh_real",) if c in by_cond]
    )
    drawn = {}
    for ax, (panel, key, ylabel) in zip(axes, PANELS):
        values = [p[key] for p in points]
        span = max(values) - min(values) or 1.0
        shown, big = dodge(points, key, OVERLAP_Y * span)
        in_block = {p["condition"] for c in big for p in c}
        for c in big:  # one label block per crowded cluster, names in the order of the markers
            names = [SHORT.get(p["condition"], p["condition"]) for p in sorted(c, key=lambda p: shown[p["condition"]])]
            ax.annotate(
                "left to right:\n" + "\n".join(names),
                (c[0]["x"], max(p[key] for p in c)),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                color=INK,
                linespacing=1.25,
                zorder=5,
            )
        # reference levels from the CSV
        for cond, color, word in (
            ("fresh_real", STRATEGIES["fresh real data"][1], "fresh real data"),
            ("no_prevention", STRATEGIES["no prevention"][1], "no prevention"),
        ):
            if cond in by_cond:
                v = by_cond[cond][key]
                ax.axhline(v, color=color, lw=1, ls=(0, (4, 3)), zorder=1, alpha=0.9)
                left = (panel, cond) in REF_LEFT
                ax.annotate(
                    f"{word} {v:.2f}" if key != "final_fid" else f"{word} {v:.1f}",
                    (0 if left else 1, v),
                    xycoords=("axes fraction", "data"),
                    xytext=(2 if left else -2, 2),
                    textcoords="offset points",
                    ha="left" if left else "right",
                    va="bottom",
                    fontsize=7,
                    color=MUTED,
                )
        # injection line, x = 0 -> 5, 10, 25, 50% -> x = 1
        ax.plot(
            [shown[p["condition"]] for p in chain],
            [p[key] for p in chain],
            color=STRATEGIES["real data injection"][1],
            lw=1.4,
            zorder=2,
            alpha=0.75,
            solid_capstyle="round",
        )
        drawn[panel] = []  # one entry per marker drawn: (condition, x, y) at the CSV values
        for p in points:
            _, color, marker = STRATEGIES[p["strategy"]]
            open_ = p["seeds"] < 5
            ax.scatter(
                shown[p["condition"]],
                p[key],
                s=60,
                marker=marker,
                zorder=4,
                linewidths=1.6 if open_ else 1.0,
                facecolors="white" if open_ else color,
                edgecolors=color if open_ else "white",
            )
            drawn[panel].append((p["condition"], p["x"], p[key]))
            if p["condition"] in in_block:
                continue
            offset, kw = label_offset(panel, p, shown, points, key)
            ax.annotate(
                SHORT.get(p["condition"], p["condition"]),
                (shown[p["condition"]], p[key]),
                xytext=offset,
                textcoords="offset points",
                fontsize=7,
                color=INK,
                zorder=5,
                **kw,
            )
        ax.set_xscale("log")
        ax.set_xlim(lo / 1.7, hi * 1.6)
        ticks = [10_000, 20_000, 50_000, 100_000, 200_000]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("real images used (log scale)", fontsize=9, color=INK)
        ax.set_ylabel(ylabel, fontsize=9, color=INK)
        ax.set_title(
            f"{panel}   " + ("What the rarest class keeps" if panel == "A" else "Image quality"),
            loc="left",
            fontsize=10,
            color=INK,
            fontweight="bold",
        )
        top = max(values)
        ax.set_ylim(-0.08 * span if key != "final_fid" else 0, top + (0.32 if key != "final_fid" else 0.12) * span)
        ax.grid(True, color=GRID, lw=0.6, zorder=0)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
    present = [s for s in STRATEGIES if any(p["strategy"] == s for p in points)]
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker=STRATEGIES[s][2],
            markersize=7,
            markerfacecolor=STRATEGIES[s][1],
            markeredgecolor="white",
            label=STRATEGIES[s][0],
        )
        for s in present
    ]
    handles.append(
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            markersize=7,
            markerfacecolor="white",
            markeredgecolor=MUTED,
            markeredgewidth=1.4,
            label="3 seeds (open)",
        )
    )
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.01, 0.01, FOOTNOTE, fontsize=6.8, color=MUTED, ha="left", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.075, 1, 0.9))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return drawn


def main(argv=None):
    """Command line: draw the cross-strategy figure from summary_all.csv."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--summary", type=Path, default=SUMMARY)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    drawn = draw(load(args.summary), args.out)
    print(f"{len(drawn['A'])} conditions -> {args.out}")
    return drawn


if __name__ == "__main__":
    main()
    sys.exit(0)
